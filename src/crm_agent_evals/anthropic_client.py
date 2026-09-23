"""The one module that imports the Anthropic SDK.

Everything here translates between our own plain-dict wire format
(agent.ModelRequest / agent.ModelResponse) and the SDK's typed objects. The
`Any`/`cast` needed to bridge that gap is confined to this file, per the
project rule that the SDK boundary is wrapped in exactly one module.
"""

from __future__ import annotations

from typing import Any, cast

import anthropic

from crm_agent_evals.agent import ModelRequest, ModelResponse, Usage
from crm_agent_evals.tools import JSONValue


class AnthropicClient:
    """Talks to the real Anthropic API. Implements the ModelClient protocol."""

    def __init__(self, api_key: str | None = None) -> None:
        self._client = anthropic.Anthropic(api_key=api_key)

    def send(self, request: ModelRequest) -> ModelResponse:
        raw_response = self._client.messages.create(
            model=request.model,
            system=request.system,
            tools=cast(Any, request.tools),
            messages=cast(Any, request.messages),
            max_tokens=request.max_tokens,
        )

        content: list[dict[str, JSONValue]] = []
        for block in raw_response.content:
            if block.type == "text":
                content.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                content.append(
                    {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": cast(dict[str, JSONValue], block.input),
                    }
                )
            # Other block types (thinking, etc.) are dropped; this agent's
            # prompts do not request them and the loop does not use them.

        usage = Usage(
            input_tokens=raw_response.usage.input_tokens,
            output_tokens=raw_response.usage.output_tokens,
        )
        stop_reason = raw_response.stop_reason or "end_turn"
        return ModelResponse(content=content, stop_reason=stop_reason, usage=usage)
