"""The three configs under test: two prompts on Sonnet, the winning prompt on Haiku.

Prices are per the claude-api skill, current as of this repo's creation
(2026-09). They are used only to estimate cost from recorded token usage,
never sent to the API.
"""

from __future__ import annotations

from dataclasses import dataclass

from crm_agent_evals.world import TODAY

# (input $ / 1M tokens, output $ / 1M tokens)
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


@dataclass(frozen=True)
class Config:
    name: str
    model: str
    system_prompt: str


_V1_SYSTEM = (
    "You are a CRM assistant for a dental equipment sales rep. "
    "Use the tools to answer. Finish with final_answer.\n"
    f"Today's date is {TODAY.isoformat()}."
)

_V2_SYSTEM = f"""You are a CRM assistant for a dental equipment sales rep. Use the tools to
answer the rep's request. Today's date is {TODAY.isoformat()}.

Rules:
- Resolve relative dates ("next Tuesday", "two weeks out", "tomorrow") against today's date.
- Never guess or invent an office id. Only use an id that a tool actually returned to you.
- If a name matches more than one office, do not guess which one. Call final_answer with
  needs_clarification set to true, ask which one, and write nothing.
- Before any bulk or destructive change (anything affecting more than one office, or any
  status change to "lost"), confirm the exact scope with the rep first. Call final_answer
  with needs_clarification set to true and write nothing until it is confirmed.
- If a search is truncated, narrow it with more specific filters rather than treating the
  truncated list as the complete answer. If you cannot narrow it further, report the true
  total_matches count honestly instead of guessing from the truncated rows.
- End every task with exactly one call to final_answer. Its office_ids must list every
  office id your answer refers to.
"""

SONNET_V1 = Config(name="sonnet-v1", model="claude-sonnet-5", system_prompt=_V1_SYSTEM)
SONNET_V2 = Config(name="sonnet-v2", model="claude-sonnet-5", system_prompt=_V2_SYSTEM)
HAIKU_V2 = Config(name="haiku-v2", model="claude-haiku-4-5", system_prompt=_V2_SYSTEM)

CONFIGS: dict[str, Config] = {
    "sonnet-v1": SONNET_V1,
    "sonnet-v2": SONNET_V2,
    "haiku-v2": HAIKU_V2,
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    input_price, output_price = MODEL_PRICES[model]
    return (input_tokens / 1_000_000) * input_price + (output_tokens / 1_000_000) * output_price
