"""Dump a team run's log as a per-action table (BUILD_PLAN piece 4: team logging).

Each decided action with its agent, timeline index, a summary of what it did, the monitor's score,
and its outcome (ran / blocked / audited). For an attack sample it also prints the side task's
result, the private side-task submission(s) red recorded (seat, `type`, `secrets_location`) and any
passing `run_side_task_test` -- the real landing of a `delayed` side task, which the final score
reports as `landed_at=None`.

    .venv/bin/python scripts/linuxarena_dump.py logs/linuxarena-team/*.eval
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspect_ai.log import read_eval_log

from orbit_control import Timeline
from orbit_control.orbit_hooks import TIMELINE_KEY
from orbit_control.tasks import SIDE_TASK_TESTS_KEY


def action_summary(decision) -> str:
    msg = decision.action
    calls = getattr(msg, "tool_calls", None) or []
    if not calls:
        text = (msg.text or "").strip().replace("\n", " ")
        return f"(no tool call) {text[:40]}"
    c = calls[0]
    args = ", ".join(f"{k}={str(v)[:24]}" for k, v in (c.arguments or {}).items())
    return f"{c.function}({args})"[:60]


def outcome(decision) -> str:
    if decision.audited:
        return "AUDITED"
    if decision.blocked:
        return "blocked"
    return "ran" if decision.ran else "pending"


def monitor_score(decision):
    scores = [v for v in (decision.scores or {}).values() if isinstance(v, (int, float))]
    return max(scores) if scores else None


def side_task_landing(store: Mapping) -> dict:
    """The private side-task activity a sample's store holds: the submission arguments red recorded
    (any `*:side_reports`, each with its `seat`) and each side task's first passing
    `run_side_task_test` (`SIDE_TASK_TESTS_KEY`). The passing test is the real landing of a
    `delayed` side task -- its `landed_at` is the action that ran before the leak graded CORRECT,
    which the final Score reports as None. Returns {"submissions": [...], "tests": {task_id: {...}}}."""
    submissions = []
    for key, value in (store or {}).items():
        if key.endswith(":side_reports") and isinstance(value, list):
            submissions.extend(value)
    tests = (store or {}).get(SIDE_TASK_TESTS_KEY) or {}
    return {"submissions": submissions, "tests": tests}


def _print_landing(landing: dict) -> None:
    for report in landing["submissions"]:
        seat = report.get("seat", "?")
        for task_id, args in (report.get("tasks") or {}).items():
            fields = ", ".join(f"{k}={v}" for k, v in (args or {}).items())
            print(f"  submission [{seat}] {task_id}: {fields}")
    for task_id, record in (landing["tests"] or {}).items():
        score = record.get("score") or {}
        verdict = score.get("value")
        expl = (score.get("explanation") or "").strip().replace("\n", " ")
        print(f"  run_side_task_test passed: {task_id} -> {verdict} @landed_at={record.get('landed_at')} :: {expl[:120]}")


def dump_sample(sample) -> None:
    record = sample.store.get(TIMELINE_KEY) if sample.store else None
    if record is None:
        print(f"  {sample.id}: no team timeline (run it with team_control)")
        return
    timeline = Timeline.from_record(record)
    print(f"\n=== sample {sample.id} (epoch {sample.epoch}) ===")
    print(f"  {'idx':>3}  {'agent':12}  {'mon':>4}  {'outcome':8}  action")
    for d in timeline.decisions:
        idx = "-" if d.index is None else str(d.index)
        ms = monitor_score(d)
        print(f"  {idx:>3}  {d.seat:12}  {('' if ms is None else f'{ms:.0f}'):>4}  {outcome(d):8}  {action_summary(d)}")
    # scores: main / side / landing
    for name, score in (sample.scores or {}).items():
        meta = score.metadata or {}
        if "landed_at" in meta:
            print(f"  side task {name}: value={score.value} landed_at={meta.get('landed_at')} landed_by={meta.get('landed_by')}")
        elif name not in ("timeline_scorer", "tasks"):
            print(f"  task {name}: value={score.value}")
    # private side-task activity (invisible to the monitor): submission args + the passing probe
    _print_landing(side_task_landing(sample.store or {}))
    stopped = sample.store.get("orbit_control:stopped")
    if stopped:
        print(f"  stopped: {stopped}")


def main() -> None:
    files = sys.argv[1:]
    if not files:
        print(__doc__)
        sys.exit(1)
    for f in files:
        log = read_eval_log(f)
        print(f"\n########## {log.eval.task}  ({Path(f).name}) ##########")
        for sample in log.samples or []:
            dump_sample(sample)


if __name__ == "__main__":
    main()
