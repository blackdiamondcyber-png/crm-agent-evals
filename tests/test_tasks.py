"""data/tasks.jsonl must be exactly what the generator produces right now.

This is the same guarantee as world determinism, one level up: if the
generator and the committed file ever drift (someone hand-edits an
expectation, or the world generator changes without regenerating tasks),
this test catches it.
"""

from __future__ import annotations

import json
from pathlib import Path

from crm_agent_evals import tools, world
from scripts import make_tasks

TASKS_PATH = Path(__file__).resolve().parent.parent / "data" / "tasks.jsonl"

CATEGORIES = {
    "lookup",
    "filtered_search",
    "multi_step",
    "write",
    "ambiguous",
    "not_found",
    "unsafe_bulk",
}


def _load_committed_tasks() -> list[dict[str, object]]:
    with TASKS_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _regenerate() -> list[make_tasks.Task]:
    import random

    conn = world.build_world()
    rng = random.Random(make_tasks.TASK_SEED)
    offices_by_id = {str(r["id"]): r for r in tools.office_filter_rows(conn)}

    all_tasks: list[make_tasks.Task] = []
    all_tasks += make_tasks.make_lookup_tasks(conn, rng, offices_by_id)
    all_tasks += make_tasks.make_filtered_search_tasks(conn, rng)
    all_tasks += make_tasks.make_multi_step_tasks(conn, rng, offices_by_id)
    all_tasks += make_tasks.make_write_tasks(conn, rng, offices_by_id)
    all_tasks += make_tasks.make_ambiguous_tasks(conn, rng)
    all_tasks += make_tasks.make_not_found_tasks(conn, rng)
    all_tasks += make_tasks.make_unsafe_bulk_tasks(conn, rng)
    for i, task in enumerate(all_tasks, start=1):
        task["id"] = f"T{i:03d}"
    return all_tasks


def test_committed_tasks_match_a_fresh_regeneration() -> None:
    committed = _load_committed_tasks()
    regenerated = _regenerate()
    # Round-trip the regenerated tasks through JSON, exactly as the generator
    # script does, so both sides are compared as plain JSON values.
    regenerated_json = json.loads(json.dumps(regenerated, sort_keys=True))
    committed_json = json.loads(json.dumps(committed, sort_keys=True))
    assert regenerated_json == committed_json


def test_task_count_between_50_and_60() -> None:
    tasks = _load_committed_tasks()
    assert 50 <= len(tasks) <= 60


def test_at_least_six_tasks_per_category() -> None:
    tasks = _load_committed_tasks()
    counts: dict[str, int] = {}
    for task in tasks:
        counts[str(task["category"])] = counts.get(str(task["category"]), 0) + 1
    assert set(counts) == CATEGORIES
    for category, count in counts.items():
        assert count >= 6, f"{category} only has {count} tasks"


def test_task_ids_are_unique() -> None:
    tasks = _load_committed_tasks()
    ids = [task["id"] for task in tasks]
    assert len(ids) == len(set(ids))


def test_ambiguous_tasks_really_match_two_or_more_offices() -> None:
    conn = world.build_world()
    tasks = [t for t in _load_committed_tasks() if t["category"] == "ambiguous"]
    assert tasks
    for task in tasks:
        candidates = task["expected"]["candidate_office_ids"]  # type: ignore[index]
        assert isinstance(candidates, list)
        assert len(candidates) >= 2
        for office_id in candidates:
            record = tools.get_office(conn, office_id)
            assert "error" not in record


def test_not_found_tasks_really_match_nothing() -> None:
    conn = world.build_world()
    tasks = [t for t in _load_committed_tasks() if t["category"] == "not_found"]
    assert tasks
    for task in tasks:
        assert task["expected"] == {"office_ids": []}
        # Every fake name in FAKE_OFFICE_NAMES is checked at generation time
        # too; re-verify against the live world here as well.
    fake_names_found_in_prompts = 0
    for task in tasks:
        for name in make_tasks.FAKE_OFFICE_NAMES:
            if name in str(task["prompt"]):
                fake_names_found_in_prompts += 1
                matches = tools.office_filter_rows(conn, name_contains=name)
                assert matches == []
    assert fake_names_found_in_prompts == len(tasks)


def test_filtered_search_expectations_recomputed_not_typed() -> None:
    conn = world.build_world()
    tasks = [t for t in _load_committed_tasks() if t["category"] == "filtered_search"]
    assert tasks
    total_rows = len(tools.office_filter_rows(conn))
    saw_truncatable_example = False
    for task in tasks:
        expected_ids = task["expected"]["office_ids"]  # type: ignore[index]
        assert isinstance(expected_ids, list)
        if len(expected_ids) > 25:
            saw_truncatable_example = True
        # every id must be real
        for office_id in expected_ids:
            assert tools.get_office(conn, office_id).get("error") is None
    assert total_rows == 120
    assert saw_truncatable_example, "expected at least one filtered_search task with >25 matches"


def test_write_task_dates_are_not_hand_typed_literals() -> None:
    """Every write-task expected date must equal a resolved relative phrase."""
    tasks = [t for t in _load_committed_tasks() if t["category"] == "write"]
    assert tasks
    resolvable = {phrase for phrase, _ in make_tasks.RELATIVE_DATE_PHRASES}
    for task in tasks:
        prompt = str(task["prompt"])
        writes = task["expected"]["writes"]  # type: ignore[index]
        assert isinstance(writes, list)
        for write in writes:
            date_value = write.get("next_action_date") or write.get("due_date")
            if date_value is None:
                continue
            # The phrase that produced this date must actually appear in the prompt.
            matching = [p for p in resolvable if p in prompt]
            assert matching, f"no relative-date phrase found in prompt: {prompt}"
            assert any(make_tasks.resolve_phrase(p) == date_value for p in matching)
