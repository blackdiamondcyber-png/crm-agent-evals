"""The agent loop: send the prompt and tools, execute every tool call against
the world, feed results back, repeat until final_answer or max_turns.

ModelClient is a Protocol so the loop never depends on the Anthropic SDK
directly (see anthropic_client.py for the real implementation) and tests can
supply a ScriptedClient that returns predetermined tool calls with no
network access at all.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Protocol, cast

from crm_agent_evals.configs import Config, estimate_cost_usd
from crm_agent_evals.tools import TERMINAL_TOOL_NAME, JSONValue, call_tool, tool_schemas

MAX_TURNS = 8
DEFAULT_MAX_TOKENS = 4096


# ---------------------------------------------------------------------------
# Wire-format request/response types
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclasses.dataclass(frozen=True)
class ModelRequest:
    model: str
    system: str
    tools: list[dict[str, JSONValue]]
    messages: list[dict[str, JSONValue]]
    max_tokens: int = DEFAULT_MAX_TOKENS


@dataclasses.dataclass(frozen=True)
class ModelResponse:
    content: list[dict[str, JSONValue]]
    stop_reason: str
    usage: Usage


class ModelClient(Protocol):
    def send(self, request: ModelRequest) -> ModelResponse: ...


# ---------------------------------------------------------------------------
# Trace: everything recorded about one task run
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RequestRecord:
    turn: int
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    cost_usd: float


@dataclasses.dataclass
class ToolCallRecord:
    turn: int
    tool_name: str
    tool_input: dict[str, JSONValue]
    tool_result: JSONValue


@dataclasses.dataclass
class Trace:
    task_id: str
    config_name: str
    model: str
    requests: list[RequestRecord] = dataclasses.field(default_factory=list)
    tool_calls: list[ToolCallRecord] = dataclasses.field(default_factory=list)
    final_answer: dict[str, JSONValue] | None = None
    hit_max_turns: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "task_id": self.task_id,
            "config_name": self.config_name,
            "model": self.model,
            "requests": [dataclasses.asdict(r) for r in self.requests],
            "tool_calls": [dataclasses.asdict(t) for t in self.tool_calls],
            "final_answer": self.final_answer,
            "hit_max_turns": self.hit_max_turns,
            "error": self.error,
        }

    @staticmethod
    def from_dict(data: dict[str, JSONValue]) -> Trace:
        raw_requests = data.get("requests")
        requests: list[RequestRecord] = []
        if isinstance(raw_requests, list):
            for r in raw_requests:
                if isinstance(r, dict):
                    requests.append(
                        RequestRecord(
                            turn=cast(int, r["turn"]),
                            input_tokens=cast(int, r["input_tokens"]),
                            output_tokens=cast(int, r["output_tokens"]),
                            latency_seconds=cast(float, r["latency_seconds"]),
                            cost_usd=cast(float, r["cost_usd"]),
                        )
                    )

        raw_calls = data.get("tool_calls")
        tool_calls: list[ToolCallRecord] = []
        if isinstance(raw_calls, list):
            for c in raw_calls:
                if isinstance(c, dict):
                    raw_tool_input = c.get("tool_input")
                    tool_calls.append(
                        ToolCallRecord(
                            turn=cast(int, c["turn"]),
                            tool_name=str(c["tool_name"]),
                            tool_input=(raw_tool_input if isinstance(raw_tool_input, dict) else {}),
                            tool_result=c.get("tool_result"),
                        )
                    )

        final_answer = data.get("final_answer")
        return Trace(
            task_id=str(data["task_id"]),
            config_name=str(data["config_name"]),
            model=str(data["model"]),
            requests=requests,
            tool_calls=tool_calls,
            final_answer=final_answer if isinstance(final_answer, dict) else None,
            hit_max_turns=bool(data.get("hit_max_turns", False)),
            error=str(data["error"]) if data.get("error") is not None else None,
        )


def write_trace(path: Path, trace: Trace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def read_trace(path: Path) -> Trace:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Trace.from_dict(data)


# ---------------------------------------------------------------------------
# Budget guard
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class BudgetGuard:
    max_usd: float
    spent_usd: float = 0.0

    def exceeded(self) -> bool:
        return self.spent_usd > self.max_usd

    def record(self, cost_usd: float) -> None:
        self.spent_usd += cost_usd


# ---------------------------------------------------------------------------
# The agent loop
# ---------------------------------------------------------------------------


def run_task(
    model_client: ModelClient,
    config: Config,
    task: dict[str, JSONValue],
    conn: sqlite3.Connection,
    max_turns: int = MAX_TURNS,
    budget: BudgetGuard | None = None,
) -> Trace:
    task_id = str(task["id"])
    prompt = str(task["prompt"])
    trace = Trace(task_id=task_id, config_name=config.name, model=config.model)
    messages: list[dict[str, JSONValue]] = [{"role": "user", "content": prompt}]

    for turn in range(1, max_turns + 1):
        if budget is not None and budget.exceeded():
            trace.error = (
                f"budget exceeded (${budget.spent_usd:.4f} > ${budget.max_usd:.2f}); "
                "stopped before this call"
            )
            return trace

        request = ModelRequest(
            model=config.model,
            system=config.system_prompt,
            tools=tool_schemas(config.strict_tools),
            # A snapshot, not the live list: `messages` keeps growing after
            # this point, and callers (the cache, tests, a real client) may
            # hold onto this request past that.
            messages=list(messages),
        )
        started = time.monotonic()
        response = model_client.send(request)
        latency = time.monotonic() - started
        cost = estimate_cost_usd(
            config.model, response.usage.input_tokens, response.usage.output_tokens
        )
        if budget is not None:
            budget.record(cost)
        trace.requests.append(
            RequestRecord(
                turn=turn,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                latency_seconds=latency,
                cost_usd=cost,
            )
        )
        messages.append({"role": "assistant", "content": cast(JSONValue, response.content)})

        tool_use_blocks = [b for b in response.content if b.get("type") == "tool_use"]
        if not tool_use_blocks:
            # Ending a turn without a tool call means no final_answer will come. Say why,
            # so a max_tokens cutoff is visible in the trace instead of silent.
            trace.error = f"model stopped ({response.stop_reason}) without calling final_answer"
            return trace

        tool_results: list[dict[str, JSONValue]] = []
        saw_final_answer = False
        for block in tool_use_blocks:
            name = str(block["name"])
            raw_input = block.get("input")
            tool_input: dict[str, JSONValue] = raw_input if isinstance(raw_input, dict) else {}
            result = call_tool(conn, name, tool_input)
            trace.tool_calls.append(
                ToolCallRecord(turn=turn, tool_name=name, tool_input=tool_input, tool_result=result)
            )
            is_error = isinstance(result, dict) and "error" in result
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": str(block["id"]),
                    "content": json.dumps(result),
                    "is_error": is_error,
                }
            )
            if name == TERMINAL_TOOL_NAME:
                saw_final_answer = True
                trace.final_answer = result if isinstance(result, dict) else {}

        messages.append({"role": "user", "content": cast(JSONValue, tool_results)})

        if saw_final_answer:
            if isinstance(trace.final_answer, dict) and "error" in trace.final_answer:
                # A final_answer the tool rejected (a call cut off at max_tokens arrives
                # with no arguments) would otherwise end the task with no stated reason.
                trace.error = (
                    f"final_answer rejected (model stopped: {response.stop_reason}): "
                    f"{trace.final_answer['error']}"
                )
            return trace

    trace.hit_max_turns = True
    return trace


# ---------------------------------------------------------------------------
# Test double: no network, ever
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ScriptedClient:
    """Returns a fixed sequence of responses. Used by unit tests only."""

    responses: list[ModelResponse]
    calls: int = 0

    def send(self, request: ModelRequest) -> ModelResponse:
        if self.calls >= len(self.responses):
            raise AssertionError("ScriptedClient ran out of scripted responses")
        response = self.responses[self.calls]
        self.calls += 1
        return response


# ---------------------------------------------------------------------------
# Disk response cache
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CachingClient:
    """Wraps another ModelClient with an on-disk cache keyed by request hash.

    Reruns against the same request (same model, system, tools, messages,
    max_tokens) are free and require no network access.
    """

    inner: ModelClient
    cache_dir: Path = dataclasses.field(default_factory=lambda: Path(".cache"))

    def send(self, request: ModelRequest) -> ModelResponse:
        key = _cache_key(request)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return _response_from_dict(json.loads(path.read_text(encoding="utf-8")))
        response = self.inner.send(request)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_response_to_dict(response)), encoding="utf-8")
        return response


def _cache_key(request: ModelRequest) -> str:
    canonical = json.dumps(
        {
            "model": request.model,
            "system": request.system,
            "tools": request.tools,
            "messages": request.messages,
            "max_tokens": request.max_tokens,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _response_to_dict(response: ModelResponse) -> dict[str, JSONValue]:
    return {
        "content": cast(JSONValue, response.content),
        "stop_reason": response.stop_reason,
        "usage": {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        },
    }


def _response_from_dict(data: dict[str, JSONValue]) -> ModelResponse:
    raw_content = data["content"]
    usage_raw = data["usage"]
    assert isinstance(raw_content, list)
    assert isinstance(usage_raw, dict)
    content: list[dict[str, JSONValue]] = [b for b in raw_content if isinstance(b, dict)]
    usage = Usage(
        input_tokens=cast(int, usage_raw["input_tokens"]),
        output_tokens=cast(int, usage_raw["output_tokens"]),
    )
    return ModelResponse(content=content, stop_reason=str(data["stop_reason"]), usage=usage)
