"""Agent loop tests using ScriptedClient. No network, ever."""

from __future__ import annotations

import dataclasses
import json

from crm_agent_evals import world
from crm_agent_evals.agent import (
    MAX_TURNS,
    BudgetGuard,
    ModelRequest,
    ModelResponse,
    ScriptedClient,
    Usage,
    run_task,
)
from crm_agent_evals.configs import SONNET_V1
from crm_agent_evals.tools import JSONValue

TASK: dict[str, JSONValue] = {"id": "T1", "category": "lookup", "prompt": "hi", "expected": {}}


def _tool_use(call_id: str, name: str, tool_input: dict[str, JSONValue]) -> dict[str, JSONValue]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": tool_input}


@dataclasses.dataclass
class RecordingClient:
    """Like ScriptedClient, but remembers every request it was sent."""

    responses: list[ModelResponse]
    sent: list[ModelRequest] = dataclasses.field(default_factory=list)
    calls: int = 0

    def send(self, request: ModelRequest) -> ModelResponse:
        self.sent.append(request)
        response = self.responses[self.calls]
        self.calls += 1
        return response


def test_stops_immediately_on_final_answer() -> None:
    conn = world.build_world()
    responses = [
        ModelResponse(
            content=[
                _tool_use(
                    "call_1",
                    "final_answer",
                    {"text": "ok", "office_ids": [], "needs_clarification": False},
                )
            ],
            stop_reason="tool_use",
            usage=Usage(input_tokens=10, output_tokens=5),
        )
    ]
    client = ScriptedClient(responses=responses)
    trace = run_task(client, SONNET_V1, TASK, conn)
    assert trace.final_answer == {"text": "ok", "office_ids": [], "needs_clarification": False}
    assert len(trace.requests) == 1
    assert not trace.hit_max_turns


def test_stops_when_model_stops_calling_tools() -> None:
    conn = world.build_world()
    responses = [
        ModelResponse(
            content=[{"type": "text", "text": "never mind"}],
            stop_reason="end_turn",
            usage=Usage(input_tokens=10, output_tokens=5),
        )
    ]
    client = ScriptedClient(responses=responses)
    trace = run_task(client, SONNET_V1, TASK, conn)
    assert trace.final_answer is None
    assert not trace.hit_max_turns
    assert len(trace.requests) == 1


def test_rejected_final_answer_records_why_the_model_stopped() -> None:
    conn = world.build_world()
    responses = [
        ModelResponse(
            content=[_tool_use("call_1", "final_answer", {})],
            stop_reason="max_tokens",
            usage=Usage(input_tokens=10, output_tokens=4096),
        )
    ]
    client = ScriptedClient(responses=responses)
    trace = run_task(client, SONNET_V1, TASK, conn)
    assert trace.final_answer is not None and "error" in trace.final_answer
    assert trace.error is not None
    assert trace.error.startswith("final_answer rejected (model stopped: max_tokens)")


def test_tool_result_is_fed_back_on_the_next_request() -> None:
    conn = world.build_world()
    responses = [
        ModelResponse(
            content=[_tool_use("call_1", "get_office", {"office_id": "OFF-0001"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=10, output_tokens=5),
        ),
        ModelResponse(
            content=[
                _tool_use(
                    "call_2",
                    "final_answer",
                    {"text": "done", "office_ids": ["OFF-0001"], "needs_clarification": False},
                )
            ],
            stop_reason="tool_use",
            usage=Usage(input_tokens=10, output_tokens=5),
        ),
    ]
    client = RecordingClient(responses=responses)
    trace = run_task(client, SONNET_V1, TASK, conn)

    assert len(trace.tool_calls) == 2
    assert trace.tool_calls[0].tool_name == "get_office"
    first_result = trace.tool_calls[0].tool_result
    assert isinstance(first_result, dict)
    assert first_result["id"] == "OFF-0001"

    # The second request must carry the first tool's result back to the model.
    assert len(client.sent) == 2
    second_request_messages = client.sent[1].messages
    last_message = second_request_messages[-1]
    assert last_message["role"] == "user"
    content = last_message["content"]
    assert isinstance(content, list)
    tool_result_block = content[0]
    assert isinstance(tool_result_block, dict)
    assert tool_result_block["type"] == "tool_result"
    assert tool_result_block["tool_use_id"] == "call_1"
    result_content = tool_result_block["content"]
    assert isinstance(result_content, str)
    parsed = json.loads(result_content)
    assert parsed["id"] == "OFF-0001"


def test_tool_error_result_reaches_the_model() -> None:
    conn = world.build_world()
    responses = [
        ModelResponse(
            content=[_tool_use("call_1", "get_office", {"office_id": "OFF-9999"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=10, output_tokens=5),
        ),
        ModelResponse(
            content=[
                _tool_use(
                    "call_2",
                    "final_answer",
                    {"text": "not found", "office_ids": [], "needs_clarification": False},
                )
            ],
            stop_reason="tool_use",
            usage=Usage(input_tokens=10, output_tokens=5),
        ),
    ]
    client = RecordingClient(responses=responses)
    trace = run_task(client, SONNET_V1, TASK, conn)

    assert trace.tool_calls[0].tool_result == {"error": "no such office: OFF-9999"}
    second_request_messages = client.sent[1].messages
    last_message = second_request_messages[-1]
    content = last_message["content"]
    assert isinstance(content, list)
    tool_result_block = content[0]
    assert isinstance(tool_result_block, dict)
    assert tool_result_block["is_error"] is True
    result_content = tool_result_block["content"]
    assert isinstance(result_content, str)
    assert "error" in result_content


def test_hits_max_turns_when_final_answer_never_called() -> None:
    conn = world.build_world()
    responses = [
        ModelResponse(
            content=[_tool_use(f"call_{i}", "get_office", {"office_id": "OFF-0001"})],
            stop_reason="tool_use",
            usage=Usage(input_tokens=10, output_tokens=5),
        )
        for i in range(MAX_TURNS)
    ]
    client = ScriptedClient(responses=responses)
    trace = run_task(client, SONNET_V1, TASK, conn)
    assert trace.hit_max_turns is True
    assert trace.final_answer is None
    assert len(trace.requests) == MAX_TURNS


def test_budget_guard_stops_before_any_call() -> None:
    conn = world.build_world()
    client = ScriptedClient(responses=[])
    budget = BudgetGuard(max_usd=1.0, spent_usd=2.0)
    trace = run_task(client, SONNET_V1, TASK, conn, budget=budget)
    assert trace.error is not None
    assert len(trace.requests) == 0
    assert client.calls == 0
