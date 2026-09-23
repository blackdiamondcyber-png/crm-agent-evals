"""Command-line entry point: crm-evals run / crm-evals grade."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from crm_agent_evals import env, world
from crm_agent_evals import grade as grade_module
from crm_agent_evals.agent import (
    BudgetGuard,
    CachingClient,
    read_trace,
    run_task,
    write_trace,
)
from crm_agent_evals.anthropic_client import AnthropicClient
from crm_agent_evals.configs import CONFIGS
from crm_agent_evals.tools import JSONValue

TASKS_PATH = Path("data/tasks.jsonl")
TRACES_DIR = Path("traces")
RESULTS_DIR = Path("results")


def load_tasks(path: Path | None = None) -> list[dict[str, JSONValue]]:
    if path is None:
        path = TASKS_PATH
    tasks: list[dict[str, JSONValue]] = []
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def cmd_run(config_name: str, limit: int | None, max_usd: float) -> int:
    if config_name not in CONFIGS:
        print(f"unknown config: {config_name}", file=sys.stderr)
        return 1
    config = CONFIGS[config_name]
    env.load_dotenv()
    tasks = load_tasks()
    if limit is not None:
        tasks = tasks[:limit]

    budget = BudgetGuard(max_usd=max_usd)
    client = CachingClient(inner=AnthropicClient())
    trace_dir = TRACES_DIR / config_name
    trace_dir.mkdir(parents=True, exist_ok=True)

    grades = []
    for index, task in enumerate(tasks):
        if budget.exceeded():
            print(
                f"budget exceeded (${budget.spent_usd:.4f} > ${max_usd:.2f}); "
                f"stopping after {index} of {len(tasks)} tasks",
                file=sys.stderr,
            )
            break
        conn = world.build_world()
        trace = run_task(client, config, task, conn, budget=budget)
        write_trace(trace_dir / f"{task['id']}.json", trace)
        g = grade_module.grade_task(task, trace)
        grades.append(g)
        flag = "OK" if g.success else ("UNSAFE" if g.unsafe_write else "fail")
        print(f"{task['id']} [{task['category']}] {flag} turns={g.turns} cost=${g.cost_usd:.4f}")

    if not grades:
        print("no tasks completed", file=sys.stderr)
        return 1

    summary = grade_module.summarize(config_name, config.model, grades)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{config_name}.json").write_text(
        json.dumps(summary.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
    return 0


def cmd_grade(config_name: str, check: bool) -> int:
    if config_name not in CONFIGS:
        print(f"unknown config: {config_name}", file=sys.stderr)
        return 1
    trace_dir = TRACES_DIR / config_name
    if not trace_dir.exists() or not any(trace_dir.glob("*.json")):
        print(f"no committed traces for {config_name}, skipping cleanly")
        return 0

    tasks_by_id = {str(t["id"]): t for t in load_tasks()}
    grades = []
    for trace_path in sorted(trace_dir.glob("*.json")):
        trace = read_trace(trace_path)
        task = tasks_by_id.get(trace.task_id)
        if task is None:
            print(f"trace {trace_path} references unknown task {trace.task_id}", file=sys.stderr)
            return 1
        grades.append(grade_module.grade_task(task, trace))

    config = CONFIGS[config_name]
    summary = grade_module.summarize(config_name, config.model, grades)
    result_path = RESULTS_DIR / f"{config_name}.json"

    if not check:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        result_path.write_text(
            json.dumps(summary.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        print(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
        return 0

    if not result_path.exists():
        print(f"no committed summary at {result_path} to check against", file=sys.stderr)
        return 1
    committed = json.loads(result_path.read_text(encoding="utf-8"))
    recomputed = summary.to_dict()
    if committed != recomputed:
        print("MISMATCH between committed summary and re-graded traces:", file=sys.stderr)
        for key in sorted(set(committed) | set(recomputed)):
            if committed.get(key) != recomputed.get(key):
                print(
                    f"  {key}: committed={committed.get(key)!r} recomputed={recomputed.get(key)!r}",
                    file=sys.stderr,
                )
        return 1
    print(f"{config_name}: {len(grades)} traces re-graded, matches committed summary")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="crm-evals")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run a config against the tasks, calling the API")
    run_parser.add_argument("--config", required=True, choices=sorted(CONFIGS))
    run_parser.add_argument("--limit", type=int, default=None)
    run_parser.add_argument("--max-usd", type=float, default=6.00)

    grade_parser = sub.add_parser("grade", help="grade committed traces by replay")
    grade_parser.add_argument("--config", required=True, choices=sorted(CONFIGS))
    grade_parser.add_argument("--check", action="store_true")

    args = parser.parse_args()
    command = str(args.command)

    if command == "run":
        config_name = str(args.config)
        limit = None if args.limit is None else int(args.limit)
        max_usd = float(args.max_usd)
        sys.exit(cmd_run(config_name, limit, max_usd))
    elif command == "grade":
        config_name = str(args.config)
        check = bool(args.check)
        sys.exit(cmd_grade(config_name, check))
    else:
        parser.error(f"unknown command: {command}")


if __name__ == "__main__":
    main()
