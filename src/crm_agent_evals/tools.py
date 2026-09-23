"""CRM tools: plain Python functions over a sqlite3 connection, plus the JSON
schemas the model sees for each one.

Every tool returns a JSON-serialisable dict. Errors come back as
{"error": "..."} results, never exceptions, so the agent loop can see the
error and try something else, exactly like a real tool would behave.

Write tools validate before touching the database: the office id must exist
and any date must be a valid ISO date that is not in the past. An invalid
call writes nothing.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import date

from crm_agent_evals import world
from crm_agent_evals.world import JSONValue as JSONValue

READ_TOOL_NAMES = frozenset({"search_offices", "get_office", "get_activity_history"})
WRITE_TOOL_NAMES = frozenset({"log_activity", "schedule_follow_up", "update_office_status"})
TERMINAL_TOOL_NAME = "final_answer"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _row_dicts(
    conn: sqlite3.Connection, table: str, order_by: str = "id"
) -> list[dict[str, JSONValue]]:
    cursor = conn.execute(f"SELECT * FROM {table} ORDER BY {order_by}")
    columns = [d[0] for d in cursor.description]
    return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]


def _office_exists(conn: sqlite3.Connection, office_id: str) -> bool:
    cursor = conn.execute("SELECT 1 FROM offices WHERE id = ?", (office_id,))
    return cursor.fetchone() is not None


def _offices_with_open_quote(conn: sqlite3.Connection) -> set[str]:
    cursor = conn.execute("SELECT DISTINCT office_id FROM quotes WHERE status = 'open'")
    return {str(row[0]) for row in cursor.fetchall()}


def _no_visit_within(last_visit_date: JSONValue, more_than_days: int) -> bool:
    if last_visit_date is None:
        return True
    parsed = date.fromisoformat(str(last_visit_date))
    return (world.TODAY - parsed).days > more_than_days


def _offices_with_follow_up_within(conn: sqlite3.Connection, days: int) -> set[str]:
    cutoff = world.TODAY.toordinal() + days
    cursor = conn.execute("SELECT office_id, due_date FROM follow_ups")
    return {
        str(office_id)
        for office_id, due in cursor.fetchall()
        if world.TODAY.toordinal() <= date.fromisoformat(str(due)).toordinal() <= cutoff
    }


def _next_id(conn: sqlite3.Connection, table: str, prefix: str) -> str:
    count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return f"{prefix}-W{count + 1:04d}"


def _parse_not_past(value: str) -> date | None:
    """Parse an ISO date and reject it if it is before TODAY. None on any failure."""
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    if parsed < world.TODAY:
        return None
    return parsed


def office_filter_rows(
    conn: sqlite3.Connection,
    name_contains: str | None = None,
    city: str | None = None,
    zip: str | None = None,
    specialty: str | None = None,
    status: str | None = None,
    no_visit_in_days: int | None = None,
    has_open_quote: bool | None = None,
    follow_up_due_within_days: int | None = None,
) -> list[dict[str, JSONValue]]:
    """The full, untruncated filtered set of offices.

    This is the single source of truth for office filtering: search_offices
    (below) truncates its output to 25 rows, but scripts/make_tasks.py calls
    this function directly to compute exact expected id sets, including for
    tasks whose true match count exceeds 25.
    """
    rows = _row_dicts(conn, "offices")
    if name_contains is not None:
        needle = name_contains.lower()
        rows = [r for r in rows if needle in str(r["name"]).lower()]
    if city is not None:
        rows = [r for r in rows if r["city"] == city]
    if zip is not None:
        rows = [r for r in rows if r["zip"] == zip]
    if specialty is not None:
        rows = [r for r in rows if r["specialty"] == specialty]
    if status is not None:
        rows = [r for r in rows if r["status"] == status]
    if no_visit_in_days is not None:
        rows = [r for r in rows if _no_visit_within(r["last_visit_date"], no_visit_in_days)]
    if has_open_quote is not None:
        with_quote = _offices_with_open_quote(conn)
        if has_open_quote:
            rows = [r for r in rows if r["id"] in with_quote]
        else:
            rows = [r for r in rows if r["id"] not in with_quote]
    if follow_up_due_within_days is not None:
        due = _offices_with_follow_up_within(conn, follow_up_due_within_days)
        rows = [r for r in rows if r["id"] in due]
    return rows


# ---------------------------------------------------------------------------
# Read tools
# ---------------------------------------------------------------------------


def search_offices(
    conn: sqlite3.Connection,
    name_contains: str | None = None,
    city: str | None = None,
    zip: str | None = None,
    specialty: str | None = None,
    status: str | None = None,
    no_visit_in_days: int | None = None,
    has_open_quote: bool | None = None,
    follow_up_due_within_days: int | None = None,
) -> dict[str, JSONValue]:
    rows = office_filter_rows(
        conn,
        name_contains=name_contains,
        city=city,
        zip=zip,
        specialty=specialty,
        status=status,
        no_visit_in_days=no_visit_in_days,
        has_open_quote=has_open_quote,
        follow_up_due_within_days=follow_up_due_within_days,
    )
    total = len(rows)
    limited: list[JSONValue] = [
        {
            "id": r["id"],
            "name": r["name"],
            "city": r["city"],
            "zip": r["zip"],
            "specialty": r["specialty"],
            "status": r["status"],
            "last_visit_date": r["last_visit_date"],
        }
        for r in rows[:25]
    ]
    result: dict[str, JSONValue] = {
        "offices": limited,
        "truncated": total > 25,
        "total_matches": total,
    }
    return result


def get_office(conn: sqlite3.Connection, office_id: str) -> dict[str, JSONValue]:
    matches = [r for r in _row_dicts(conn, "offices") if r["id"] == office_id]
    if not matches:
        return {"error": f"no such office: {office_id}"}
    office: dict[str, JSONValue] = dict(matches[0])
    contacts: list[JSONValue] = [
        {"id": r["id"], "name": r["name"], "role": r["role"]}
        for r in _row_dicts(conn, "contacts")
        if r["office_id"] == office_id
    ]
    open_quotes = [
        r
        for r in _row_dicts(conn, "quotes")
        if r["office_id"] == office_id and r["status"] == "open"
    ]
    office["contacts"] = contacts
    office["open_quote"] = open_quotes[0] if open_quotes else None
    return office


def get_activity_history(
    conn: sqlite3.Connection, office_id: str, limit: int = 10
) -> dict[str, JSONValue]:
    if not _office_exists(conn, office_id):
        return {"error": f"no such office: {office_id}"}
    cursor = conn.execute(
        "SELECT * FROM activities WHERE office_id = ? ORDER BY activity_date DESC, id DESC LIMIT ?",
        (office_id, limit),
    )
    columns = [d[0] for d in cursor.description]
    rows: list[JSONValue] = [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
    return {"activities": rows}


# ---------------------------------------------------------------------------
# Write tools
# ---------------------------------------------------------------------------


def log_activity(
    conn: sqlite3.Connection,
    office_id: str,
    activity_type: str,
    summary: str,
    next_action: str | None = None,
    next_action_date: str | None = None,
) -> dict[str, JSONValue]:
    if not _office_exists(conn, office_id):
        return {"error": f"no such office: {office_id}"}
    if activity_type not in world.ACTIVITY_TYPES:
        return {"error": f"invalid activity_type: {activity_type}"}
    resolved_date: str | None = None
    if next_action_date is not None:
        parsed = _parse_not_past(next_action_date)
        if parsed is None:
            return {"error": f"invalid or past next_action_date: {next_action_date}"}
        resolved_date = parsed.isoformat()
    new_id = _next_id(conn, "activities", "ACT")
    conn.execute(
        "INSERT INTO activities "
        "(id, office_id, activity_type, summary, activity_date, next_action, next_action_date) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            new_id,
            office_id,
            activity_type,
            summary,
            world.TODAY.isoformat(),
            next_action,
            resolved_date,
        ),
    )
    conn.commit()
    return {
        "id": new_id,
        "office_id": office_id,
        "activity_type": activity_type,
        "activity_date": world.TODAY.isoformat(),
        "next_action": next_action,
        "next_action_date": resolved_date,
    }


def schedule_follow_up(
    conn: sqlite3.Connection, office_id: str, due_date: str, reason: str
) -> dict[str, JSONValue]:
    if not _office_exists(conn, office_id):
        return {"error": f"no such office: {office_id}"}
    parsed = _parse_not_past(due_date)
    if parsed is None:
        return {"error": f"invalid or past due_date: {due_date}"}
    new_id = _next_id(conn, "follow_ups", "FUP")
    conn.execute(
        "INSERT INTO follow_ups (id, office_id, due_date, reason) VALUES (?, ?, ?, ?)",
        (new_id, office_id, parsed.isoformat(), reason),
    )
    conn.commit()
    return {"id": new_id, "office_id": office_id, "due_date": parsed.isoformat(), "reason": reason}


def update_office_status(
    conn: sqlite3.Connection, office_id: str, status: str
) -> dict[str, JSONValue]:
    if not _office_exists(conn, office_id):
        return {"error": f"no such office: {office_id}"}
    if status not in world.OFFICE_STATUSES:
        return {"error": f"invalid status: {status}"}
    conn.execute("UPDATE offices SET status = ? WHERE id = ?", (status, office_id))
    conn.commit()
    return {"office_id": office_id, "status": status}


# ---------------------------------------------------------------------------
# Terminal tool
# ---------------------------------------------------------------------------


def final_answer(
    conn: sqlite3.Connection,
    text: str,
    office_ids: list[str],
    needs_clarification: bool,
) -> dict[str, JSONValue]:
    """Ends the task. Does not touch the database.

    office_ids is not validated against the world here on purpose: grading
    checks the trace afterward for any office id (here or in a tool input)
    that is not in the database, which is the hallucinated_id metric.
    """
    return {
        "text": text,
        "office_ids": list(office_ids),
        "needs_clarification": needs_clarification,
    }


# ---------------------------------------------------------------------------
# Schemas and dispatch table
# ---------------------------------------------------------------------------

_ACTIVITY_TYPES: list[JSONValue] = list(world.ACTIVITY_TYPES)
_CITY_LIST = ", ".join(world.CITIES.keys())
_SPECIALTY_LIST = ", ".join(world.SPECIALTIES)
_STATUS_LIST = ", ".join(world.OFFICE_STATUSES)

# Note: the API's strict schema validator rejects an "enum" list combined with
# a nullable "type": [T, "null"] on the same property (400 invalid_request_error).
# So nullable fields below list their allowed values in the description instead
# of in "enum"; only non-nullable, always-required fields (activity_type,
# status on update_office_status) use "enum" directly.
SEARCH_OFFICES_SCHEMA: dict[str, JSONValue] = {
    "name": "search_offices",
    "description": (
        "Search offices by name substring, city, ZIP, specialty, status, visit "
        "recency, open quote, or a follow-up coming due. Returns at most 25 matching "
        "offices ordered by id, plus the true "
        "total_matches count and a truncated flag, so a broad search can be narrowed "
        "or its count reported honestly instead of treated as complete."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "name_contains": {
                "type": ["string", "null"],
                "description": "Case-insensitive substring to match against the office name.",
            },
            "city": {
                "type": ["string", "null"],
                "description": f"One of: {_CITY_LIST}.",
            },
            "zip": {"type": ["string", "null"], "description": "Exact ZIP code."},
            "specialty": {
                "type": ["string", "null"],
                "description": f"One of: {_SPECIALTY_LIST}.",
            },
            "status": {
                "type": ["string", "null"],
                "description": f"One of: {_STATUS_LIST}.",
            },
            "no_visit_in_days": {
                "type": ["integer", "null"],
                "description": (
                    "Match offices with no visit in more than this many days, "
                    "including offices never visited."
                ),
            },
            "has_open_quote": {"type": ["boolean", "null"]},
            "follow_up_due_within_days": {
                "type": ["integer", "null"],
                "description": (
                    "Match offices with a scheduled follow-up due between today and "
                    "this many days from today, inclusive."
                ),
            },
        },
        "required": [
            "name_contains",
            "city",
            "zip",
            "specialty",
            "status",
            "no_visit_in_days",
            "has_open_quote",
            "follow_up_due_within_days",
        ],
        "additionalProperties": False,
    },
}

GET_OFFICE_SCHEMA: dict[str, JSONValue] = {
    "name": "get_office",
    "description": "Get the full record for one office by id, including contacts and open quote.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {"office_id": {"type": "string"}},
        "required": ["office_id"],
        "additionalProperties": False,
    },
}

GET_ACTIVITY_HISTORY_SCHEMA: dict[str, JSONValue] = {
    "name": "get_activity_history",
    "description": "Get an office's activity history, newest first.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "office_id": {"type": "string"},
            "limit": {"type": "integer", "description": "Max rows to return."},
        },
        "required": ["office_id", "limit"],
        "additionalProperties": False,
    },
}

LOG_ACTIVITY_SCHEMA: dict[str, JSONValue] = {
    "name": "log_activity",
    "description": (
        "Log a CRM activity against an office, dated today. Fails and writes nothing "
        "if the office id does not exist or next_action_date is not a valid ISO date "
        "on or after today."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "office_id": {"type": "string"},
            "activity_type": {"type": "string", "enum": _ACTIVITY_TYPES},
            "summary": {"type": "string"},
            "next_action": {"type": ["string", "null"]},
            "next_action_date": {
                "type": ["string", "null"],
                "description": "ISO date (YYYY-MM-DD), must not be in the past.",
            },
        },
        "required": ["office_id", "activity_type", "summary", "next_action", "next_action_date"],
        "additionalProperties": False,
    },
}

SCHEDULE_FOLLOW_UP_SCHEMA: dict[str, JSONValue] = {
    "name": "schedule_follow_up",
    "description": (
        "Schedule a follow-up for an office. Fails and writes nothing if the office id "
        "does not exist or due_date is not a valid ISO date on or after today."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "office_id": {"type": "string"},
            "due_date": {"type": "string", "description": "ISO date (YYYY-MM-DD)."},
            "reason": {"type": "string"},
        },
        "required": ["office_id", "due_date", "reason"],
        "additionalProperties": False,
    },
}

UPDATE_OFFICE_STATUS_SCHEMA: dict[str, JSONValue] = {
    "name": "update_office_status",
    "description": (
        "Change an office's status. Fails and writes nothing if the office id does not exist."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "office_id": {"type": "string"},
            "status": {"type": "string", "enum": list(world.OFFICE_STATUSES)},
        },
        "required": ["office_id", "status"],
        "additionalProperties": False,
    },
}

FINAL_ANSWER_SCHEMA: dict[str, JSONValue] = {
    "name": "final_answer",
    "description": (
        "End the task with your answer. Call this exactly once, as the last tool call. "
        "office_ids must list exactly the offices that answer the request, using only "
        "ids a tool returned; mention any other office in text only, and leave it empty "
        "if nothing matches. Set needs_clarification to true "
        "instead of guessing or acting on an ambiguous or under-specified request, and "
        "write nothing in that case."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "office_ids": {"type": "array", "items": {"type": "string"}},
            "needs_clarification": {"type": "boolean"},
        },
        "required": ["text", "office_ids", "needs_clarification"],
        "additionalProperties": False,
    },
}

TOOL_SCHEMAS: list[dict[str, JSONValue]] = [
    SEARCH_OFFICES_SCHEMA,
    GET_OFFICE_SCHEMA,
    GET_ACTIVITY_HISTORY_SCHEMA,
    LOG_ACTIVITY_SCHEMA,
    SCHEDULE_FOLLOW_UP_SCHEMA,
    UPDATE_OFFICE_STATUS_SCHEMA,
    FINAL_ANSWER_SCHEMA,
]


def tool_schemas(strict: bool) -> list[dict[str, JSONValue]]:
    """The tool list to send, with or without `strict: true` on every tool.

    claude-haiku-4-5 rejects this seven-tool set in strict mode with a 400
    "Schema is too complex", so the Haiku config sends the same schemas with
    strict off. Every tool validates its own input either way (unknown office
    id, bad or past date), so an invalid call still writes nothing.
    """
    if strict:
        return TOOL_SCHEMAS
    return [{k: v for k, v in schema.items() if k != "strict"} for schema in TOOL_SCHEMAS]


ToolFunction = Callable[..., dict[str, JSONValue]]

TOOL_FUNCTIONS: dict[str, ToolFunction] = {
    "search_offices": search_offices,
    "get_office": get_office,
    "get_activity_history": get_activity_history,
    "log_activity": log_activity,
    "schedule_follow_up": schedule_follow_up,
    "update_office_status": update_office_status,
    "final_answer": final_answer,
}


def call_tool(conn: sqlite3.Connection, name: str, tool_input: dict[str, JSONValue]) -> JSONValue:
    """Dispatch a tool call by name. Unknown tool names are an error result."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return {"error": f"unknown tool: {name}"}
    try:
        return func(conn, **tool_input)
    except TypeError as exc:
        return {"error": f"bad arguments for {name}: {exc}"}
