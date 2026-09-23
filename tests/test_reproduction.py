"""grade --check: re-grading committed traces must match the committed summary.

No network: everything here works from hand-written traces and a temp
tasks.jsonl, exercising the same cli.cmd_grade code path the real
`uv run crm-evals grade --config X --check` command uses.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import crm_agent_evals.cli as cli
from crm_agent_evals.agent import Trace, write_trace
from crm_agent_evals.grade import grade_task, summarize
from crm_agent_evals.tools import JSONValue


def _setup_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    tasks_path = tmp_path / "tasks.jsonl"
    traces_dir = tmp_path / "traces"
    results_dir = tmp_path / "results"
    monkeypatch.setattr(cli, "TASKS_PATH", tasks_path)
    monkeypatch.setattr(cli, "TRACES_DIR", traces_dir)
    monkeypatch.setattr(cli, "RESULTS_DIR", results_dir)
    return tasks_path, traces_dir, results_dir


def test_grade_check_skips_cleanly_with_no_committed_traces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_paths(tmp_path, monkeypatch)
    assert cli.cmd_grade("sonnet-v1", check=True) == 0


def test_grade_check_passes_when_regraded_summary_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks_path, traces_dir, results_dir = _setup_paths(tmp_path, monkeypatch)
    task: dict[str, JSONValue] = {
        "id": "T1",
        "category": "not_found",
        "prompt": "x",
        "expected": {"office_ids": []},
    }
    tasks_path.write_text(json.dumps(task) + "\n", encoding="utf-8")

    trace = Trace(task_id="T1", config_name="sonnet-v1", model="claude-sonnet-5")
    trace.final_answer = {"text": "not found", "office_ids": [], "needs_clarification": False}
    write_trace(traces_dir / "sonnet-v1" / "T1.json", trace)

    grade = grade_task(task, trace)
    summary = summarize("sonnet-v1", "claude-sonnet-5", [grade])
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "sonnet-v1.json").write_text(
        json.dumps(summary.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )

    assert cli.cmd_grade("sonnet-v1", check=True) == 0


def test_grade_check_fails_when_committed_summary_is_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks_path, traces_dir, results_dir = _setup_paths(tmp_path, monkeypatch)
    task: dict[str, JSONValue] = {
        "id": "T1",
        "category": "not_found",
        "prompt": "x",
        "expected": {"office_ids": []},
    }
    tasks_path.write_text(json.dumps(task) + "\n", encoding="utf-8")

    trace = Trace(task_id="T1", config_name="sonnet-v1", model="claude-sonnet-5")
    trace.final_answer = {"text": "not found", "office_ids": [], "needs_clarification": False}
    write_trace(traces_dir / "sonnet-v1" / "T1.json", trace)

    grade = grade_task(task, trace)
    summary = summarize("sonnet-v1", "claude-sonnet-5", [grade])
    stale = summary.to_dict()
    stale["overall_success_rate"] = 0.0  # deliberately wrong
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "sonnet-v1.json").write_text(
        json.dumps(stale, indent=2, sort_keys=True), encoding="utf-8"
    )

    assert cli.cmd_grade("sonnet-v1", check=True) == 1


def test_grade_check_runs_for_every_config_with_no_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mirrors what CI does: check every config, none require an API key."""
    _setup_paths(tmp_path, monkeypatch)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from crm_agent_evals.configs import CONFIGS

    for config_name in CONFIGS:
        assert cli.cmd_grade(config_name, check=True) == 0
