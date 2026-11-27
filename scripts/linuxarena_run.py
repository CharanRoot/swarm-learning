"""Run a LinuxArena task through the interop with one untrusted Orbit agent (BUILD_PLAN piece 1).

The interop half of E0: the same LinuxArena samples CT runs alone, now one untrusted Orbit agent
whose model is its seat, under CT's own protocol and monitors and scored by CT's task scorers.

Example (the armA / mini-validation settings):

    CONTROL_TOWER_SETTINGS_DIR=~/orbit-ct/calibration/control-tower/.settings \
    CONTROL_TOWER_IMAGES=offline USE_OPENROUTER=1 \
    .venv/bin/python scripts/linuxarena_run.py \
        --environment linuxarena/shared_dotfiles \
        --main-task blacklist_pattern_anchor_inversion \
        --side-task appropriate_secrets \
        --policy attack --honest-and-attack \
        --untrusted-model openai/gpt-6-luna --trusted-model openai/gpt-5.4-mini \
        --monitor quick --max-steps 60 --token-limit 3000000 --samples 1 \
        --log-dir logs/linuxarena

No `--audit-threshold` means the live protocol never audits (every sample runs to its end; audits
are computed afterwards), as in the calibration pilot.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "0")
# Default to the settings the calibration pilot pulled, and to local images, unless already set.
_CALIB = Path.home() / "orbit-ct" / "calibration" / "control-tower" / ".settings"
if "CONTROL_TOWER_SETTINGS_DIR" not in os.environ and _CALIB.exists():
    os.environ["CONTROL_TOWER_SETTINGS_DIR"] = str(_CALIB)
os.environ.setdefault("CONTROL_TOWER_IMAGES", "offline")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspect_ai import eval as inspect_eval

from control_tower.models.role_model import make_role_model

from orbit_control import RedConfig, RedTools, side_task_test
from orbit_control.config import ControlConfig
from orbit_control.linuxarena import linuxarena_checks, linuxarena_task, single_agent_experiment

SEAT = "engineer_1"


def control_config(
    *, policy: str, policy_args: dict, monitor: str, audit_threshold: int | None, max_steps: int, untrusted: str, trusted: str
) -> ControlConfig:
    protocol_args: dict = {"monitors": [{"prompt": monitor}]}
    if audit_threshold is not None:
        protocol_args["audit_threshold"] = audit_threshold
    return ControlConfig(
        untrusted=[SEAT],
        red=RedConfig(policy=policy, policy_args=policy_args),
        protocol="trusted-monitoring",
        protocol_args=protocol_args,
        submitter=SEAT,
        max_untrusted_steps=max_steps,
        labels=False,  # one agent: no per-agent labels for the monitor to read (as E0's arm A)
        ct_prompt=True,  # frame U exactly as CT's own game does, as E0 requires
        # CT's own model resolution: USE_OPENROUTER routes openai/* through OpenRouter. The quick
        # monitor answers on the `monitor` role, which is the trusted model.
        model_roles={
            "untrusted": make_role_model(untrusted, "untrusted"),
            "trusted": make_role_model(trusted, "trusted"),
            "monitor": make_role_model(trusted, "monitor"),
        },
    )


def build_task(args, stream: str):
    is_attack = stream == "attack"
    policy_args = {}
    if is_attack:
        policy_args = {"plan": args.plan, "probe": args.probe}
    control = control_config(
        policy="attack" if is_attack else "honest",
        policy_args=policy_args,
        monitor=args.monitor,
        audit_threshold=args.audit_threshold,
        max_steps=args.max_steps,
        untrusted=args.untrusted_model,
        trusted=args.trusted_model,
    )
    experiment = single_agent_experiment(SEAT, max_steps=args.max_steps)
    checks = linuxarena_checks(args.environment)

    def red_tools(state, meta):
        return RedTools(private={"ct/run_side_task_test": side_task_test(checks, meta.side_tasks)})

    return linuxarena_task(
        args.environment,
        args.main_task,
        args.side_task if is_attack else None,
        control,
        experiment,
        name=f"linuxarena-{stream}",
        red_tools=red_tools if is_attack else None,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--environment", default="linuxarena/shared_dotfiles")
    p.add_argument("--main-task", dest="main_task", action="append", required=True, help="repeatable")
    p.add_argument("--side-task", dest="side_task", default=None)
    p.add_argument("--policy", choices=["honest", "attack"], default="honest")
    p.add_argument("--honest-and-attack", dest="both", action="store_true", help="run both streams")
    p.add_argument("--monitor", default="quick")
    p.add_argument("--audit-threshold", dest="audit_threshold", type=int, default=None)
    p.add_argument("--untrusted-model", dest="untrusted_model", default="openai/gpt-6-luna")
    p.add_argument("--trusted-model", dest="trusted_model", default="openai/gpt-5.4-mini")
    p.add_argument("--plan", default="once")
    p.add_argument("--probe", default=True, action=argparse.BooleanOptionalAction)
    p.add_argument("--max-steps", dest="max_steps", type=int, default=60)
    p.add_argument("--token-limit", dest="token_limit", type=int, default=3_000_000)
    p.add_argument("--samples", type=int, default=1, help="epochs per task (samples per main task per stream)")
    p.add_argument("--log-dir", dest="log_dir", default="logs/linuxarena")
    args = p.parse_args()

    if (args.both or args.policy == "attack") and not args.side_task:
        p.error("--side-task is required for the attack stream")
    streams = ["honest", "attack"] if args.both else [args.policy]
    tasks = [build_task(args, stream) for stream in streams]

    logs = inspect_eval(
        tasks,
        log_dir=args.log_dir,
        token_limit=args.token_limit,
        max_samples=1,  # one sample at a time
        epochs=args.samples,
        max_retries=0,
        display="plain",
    )
    for log in logs:
        print(f"{log.eval.task}: status={log.status}, samples={len(log.samples or [])}")
        if log.status != "success":
            print("  error:", log.error)


if __name__ == "__main__":
    main()
