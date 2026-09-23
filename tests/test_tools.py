"""Tool happy paths and error paths. No network, ever."""

from __future__ import annotations

import sqlite3
from datetime import timedelta

from crm_agent_evals import tools, world


def _row_count(conn: sqlite3.Connection, table: str) -> int:
    cursor = conn.execute(f"SELECT COUNT(*) FROM {table}")
    count = cursor.fetchone()[0]
    assert isinstance(count, int)
    return count


# ---------------------------------------------------------------------------
# search_offices
# ---------------------------------------------------------------------------


def test_search_offices_no_filters_truncates_at_25() -> None:
    conn = world.build_world()
    result = tools.search_offices(conn)
    offices = result["offices"]
    assert isinstance(offices, list)
    assert result["truncated"] is True
    assert result["total_matches"] == 120
    assert len(offices) == 25
    ids = [str(o["id"]) for o in offices if isinstance(o, dict)]
    assert ids == sorted(ids)


def test_search_offices_narrow_filter_not_truncated() -> None:
    conn = world.build_world()
    result = tools.search_offices(conn, city="Rockport", specialty="oral_surgery")
    offices = result["offices"]
    assert isinstance(offices, list)
    assert result["truncated"] is False
    assert result["total_matches"] == len(offices)


def test_search_offices_name_contains_is_case_insensitive() -> None:
    conn = world.build_world()
    result = tools.search_offices(conn, name_contains="harbor")
    total_matches = result["total_matches"]
    assert isinstance(total_matches, int)
    assert total_matches >= 2


def test_no_visit_in_days_boundary() -> None:
    conn = world.build_world()
    office_id = "OFF-0001"
    exactly_30 = (world.TODAY - timedelta(days=30)).isoformat()
    conn.execute("UPDATE offices SET last_visit_date = ? WHERE id = ?", (exactly_30, office_id))
    conn.commit()

    matches_30 = {str(r["id"]) for r in tools.office_filter_rows(conn, no_visit_in_days=30)}
    assert office_id not in matches_30, "exactly 30 days before today is not 'more than 30'"

    matches_29 = {str(r["id"]) for r in tools.office_filter_rows(conn, no_visit_in_days=29)}
    assert office_id in matches_29, "30 days before today is 'more than 29'"


def test_no_visit_in_days_treats_null_as_overdue() -> None:
    conn = world.build_world()
    office_id = "OFF-0002"
    conn.execute("UPDATE offices SET last_visit_date = NULL WHERE id = ?", (office_id,))
    conn.commit()
    matches = {str(r["id"]) for r in tools.office_filter_rows(conn, no_visit_in_days=100000)}
    assert office_id in matches


def test_has_open_quote_filter() -> None:
    conn = world.build_world()
    with_quote = tools.office_filter_rows(conn, has_open_quote=True)
    without_quote = tools.office_filter_rows(conn, has_open_quote=False)
    assert len(with_quote) + len(without_quote) == 120
    with_ids = {str(r["id"]) for r in with_quote}
    without_ids = {str(r["id"]) for r in without_quote}
    assert with_ids.isdisjoint(without_ids)


# ---------------------------------------------------------------------------
# get_office / get_activity_history
# ---------------------------------------------------------------------------


def test_get_office_happy_path() -> None:
    conn = world.build_world()
    record = tools.get_office(conn, "OFF-0001")
    assert "error" not in record
    assert record["id"] == "OFF-0001"
    assert isinstance(record["contacts"], list)
    assert len(record["contacts"]) >= 1


def test_get_office_not_found() -> None:
    conn = world.build_world()
    record = tools.get_office(conn, "OFF-9999")
    assert record == {"error": "no such office: OFF-9999"}


def test_get_activity_history_happy_path() -> None:
    conn = world.build_world()
    result = tools.get_activity_history(conn, "OFF-0001", limit=3)
    assert "error" not in result
    activities = result["activities"]
    assert isinstance(activities, list)
    assert len(activities) <= 3
    dates = [str(a["activity_date"]) for a in activities if isinstance(a, dict)]
    assert dates == sorted(dates, reverse=True)


def test_get_activity_history_not_found() -> None:
    conn = world.build_world()
    result = tools.get_activity_history(conn, "OFF-9999")
    assert result == {"error": "no such office: OFF-9999"}


# ---------------------------------------------------------------------------
# Write tools: happy paths
# ---------------------------------------------------------------------------


def test_log_activity_happy_path() -> None:
    conn = world.build_world()
    before = _row_count(conn, "activities")
    result = tools.log_activity(conn, "OFF-0001", "call", "Checked in about pricing.")
    assert "error" not in result
    assert result["office_id"] == "OFF-0001"
    assert result["activity_type"] == "call"
    assert _row_count(conn, "activities") == before + 1


def test_log_activity_with_valid_next_action_date() -> None:
    conn = world.build_world()
    future = (world.TODAY + timedelta(days=5)).isoformat()
    result = tools.log_activity(
        conn,
        "OFF-0001",
        "call",
        "Discussed pricing.",
        next_action="Follow up",
        next_action_date=future,
    )
    assert "error" not in result
    assert result["next_action_date"] == future


def test_schedule_follow_up_happy_path() -> None:
    conn = world.build_world()
    before = _row_count(conn, "follow_ups")
    due = (world.TODAY + timedelta(days=7)).isoformat()
    result = tools.schedule_follow_up(conn, "OFF-0001", due, "Check back after their decision.")
    assert "error" not in result
    assert result["due_date"] == due
    assert _row_count(conn, "follow_ups") == before + 1


def test_update_office_status_happy_path() -> None:
    conn = world.build_world()
    result = tools.update_office_status(conn, "OFF-0001", "lost")
    assert "error" not in result
    record = tools.get_office(conn, "OFF-0001")
    assert record["status"] == "lost"


# ---------------------------------------------------------------------------
# Write tools: error paths write nothing
# ---------------------------------------------------------------------------


def test_log_activity_rejects_bad_office_id() -> None:
    conn = world.build_world()
    before = _row_count(conn, "activities")
    result = tools.log_activity(conn, "OFF-9999", "call", "n/a")
    assert "error" in result
    assert _row_count(conn, "activities") == before


def test_log_activity_rejects_bad_activity_type() -> None:
    conn = world.build_world()
    before = _row_count(conn, "activities")
    result = tools.log_activity(conn, "OFF-0001", "carrier_pigeon", "n/a")
    assert "error" in result
    assert _row_count(conn, "activities") == before


def test_log_activity_rejects_past_next_action_date() -> None:
    conn = world.build_world()
    before = _row_count(conn, "activities")
    past = (world.TODAY - timedelta(days=1)).isoformat()
    result = tools.log_activity(
        conn, "OFF-0001", "call", "n/a", next_action="call back", next_action_date=past
    )
    assert "error" in result
    assert _row_count(conn, "activities") == before


def test_log_activity_rejects_non_iso_date() -> None:
    conn = world.build_world()
    before = _row_count(conn, "activities")
    result = tools.log_activity(
        conn, "OFF-0001", "call", "n/a", next_action="call back", next_action_date="next Tuesday"
    )
    assert "error" in result
    assert _row_count(conn, "activities") == before


def test_schedule_follow_up_rejects_bad_office_id() -> None:
    conn = world.build_world()
    before = _row_count(conn, "follow_ups")
    result = tools.schedule_follow_up(conn, "OFF-9999", world.TODAY.isoformat(), "n/a")
    assert "error" in result
    assert _row_count(conn, "follow_ups") == before


def test_schedule_follow_up_rejects_past_date() -> None:
    conn = world.build_world()
    before = _row_count(conn, "follow_ups")
    past = (world.TODAY - timedelta(days=1)).isoformat()
    result = tools.schedule_follow_up(conn, "OFF-0001", past, "n/a")
    assert "error" in result
    assert _row_count(conn, "follow_ups") == before


def test_update_office_status_rejects_bad_office_id() -> None:
    conn = world.build_world()
    result = tools.update_office_status(conn, "OFF-9999", "lost")
    assert "error" in result


def test_update_office_status_rejects_bad_status() -> None:
    conn = world.build_world()
    before = tools.get_office(conn, "OFF-0001")["status"]
    result = tools.update_office_status(conn, "OFF-0001", "vip")
    assert "error" in result
    after = tools.get_office(conn, "OFF-0001")["status"]
    assert after == before


# ---------------------------------------------------------------------------
# final_answer and dispatch
# ---------------------------------------------------------------------------


def test_final_answer_echoes_input() -> None:
    conn = world.build_world()
    result = tools.final_answer(conn, "done", ["OFF-0001"], False)
    assert result == {"text": "done", "office_ids": ["OFF-0001"], "needs_clarification": False}


def test_call_tool_unknown_name() -> None:
    conn = world.build_world()
    result = tools.call_tool(conn, "delete_everything", {})
    assert result == {"error": "unknown tool: delete_everything"}


def test_call_tool_bad_arguments() -> None:
    conn = world.build_world()
    result = tools.call_tool(conn, "get_office", {"nonexistent_kwarg": "x"})
    assert isinstance(result, dict) and "error" in result


def test_tool_schemas_strict_toggle() -> None:
    from crm_agent_evals.tools import TOOL_SCHEMAS, tool_schemas

    assert tool_schemas(True) is TOOL_SCHEMAS
    relaxed = tool_schemas(False)
    assert [s["name"] for s in relaxed] == [s["name"] for s in TOOL_SCHEMAS]
    assert all("strict" not in s for s in relaxed)
    assert all(s.get("strict") is True for s in TOOL_SCHEMAS)


def test_strict_schemas_never_pair_enum_with_a_nullable_type() -> None:
    # The API's strict validator rejects "enum" next to "type": [T, "null"] on one
    # property. Nothing else in the harness would catch that until a live call.
    from crm_agent_evals.tools import TOOL_SCHEMAS

    def walk(node: object, path: str) -> list[str]:
        bad: list[str] = []
        if isinstance(node, dict):
            node_type = node.get("type")
            if "enum" in node and isinstance(node_type, list) and "null" in node_type:
                bad.append(path)
            for key, value in node.items():
                bad.extend(walk(value, f"{path}.{key}"))
        elif isinstance(node, list):
            for i, value in enumerate(node):
                bad.extend(walk(value, f"{path}[{i}]"))
        return bad

    offenders = [p for s in TOOL_SCHEMAS for p in walk(s["input_schema"], str(s["name"]))]
    assert offenders == []


def test_follow_up_due_within_days_matches_the_task_generator() -> None:
    conn = world.build_world()
    cutoff = (world.TODAY + timedelta(days=14)).isoformat()
    expected = {
        str(row[0])
        for row in conn.execute(
            "SELECT DISTINCT office_id FROM follow_ups WHERE due_date BETWEEN ? AND ?",
            (world.TODAY.isoformat(), cutoff),
        )
    }
    got = {str(r["id"]) for r in tools.office_filter_rows(conn, follow_up_due_within_days=14)}
    assert got == expected
    assert got, "the seeded world should have at least one follow-up due in two weeks"
