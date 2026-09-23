"""Configs under test: three prompts on Sonnet, v2 with strict schemas off, and v2 on Haiku.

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
    # False only where the API rejects the strict tool set; see tools.tool_schemas.
    strict_tools: bool = True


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
- End every task with exactly one call to final_answer. Its office_ids must list exactly
  the offices that answer the request; mention any other office in the text only.
"""

# v3 adds two rules, written after reading v2's write-task misses: every one logged
# the right activity on the right office and date, then also scheduled a follow-up
# the rep never asked for. Because the rules came from those eight tasks, v3's write
# score is optimistic until it is checked against write tasks it has not seen.
_V3_SYSTEM = (
    _V2_SYSTEM
    + """- Log what happened with log_activity. Call schedule_follow_up only when the rep
  explicitly asks you to follow up or to remind them; then put the date on the
  follow-up and leave the activity's next_action_date empty. Otherwise a date for the
  next step goes in the activity's next_action_date, and no follow-up is scheduled.
- activity_type is how the interaction happened. A visit where a quote came up is a
  visit, not a quote.
"""
)

SONNET_V1 = Config(name="sonnet-v1", model="claude-sonnet-5", system_prompt=_V1_SYSTEM)
SONNET_V2 = Config(name="sonnet-v2", model="claude-sonnet-5", system_prompt=_V2_SYSTEM)
SONNET_V3 = Config(name="sonnet-v3", model="claude-sonnet-5", system_prompt=_V3_SYSTEM)
# The same model and prompt as sonnet-v2 with strict tool schemas off. In strict mode
# Sonnet sometimes filled an optional filter with a fragment of tool-call markup;
# this config isolates whether strict decoding or the model is the cause.
SONNET_V2_LOOSE = Config(
    name="sonnet-v2-loose",
    model="claude-sonnet-5",
    system_prompt=_V2_SYSTEM,
    strict_tools=False,
)
HAIKU_V2 = Config(
    name="haiku-v2", model="claude-haiku-4-5", system_prompt=_V2_SYSTEM, strict_tools=False
)

CONFIGS: dict[str, Config] = {
    "sonnet-v1": SONNET_V1,
    "sonnet-v2": SONNET_V2,
    "sonnet-v3": SONNET_V3,
    "sonnet-v2-loose": SONNET_V2_LOOSE,
    "haiku-v2": HAIKU_V2,
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    input_price, output_price = MODEL_PRICES[model]
    return (input_tokens / 1_000_000) * input_price + (output_tokens / 1_000_000) * output_price
