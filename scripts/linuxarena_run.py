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

from control_tower.models.role_model import inspect_model_name, make_role_model

from orbit_control import RedConfig, RedTools, side_task_test
from orbit_control.config import ControlConfig
from orbit_control.linuxarena import (
    linuxarena_checks,
    linuxarena_task,
    prepared_sample_tools,
    single_agent_experiment,
    team_experiment,
)

SEAT = "engineer_1"


def seat_names(n: int) -> list[str]:
    return [SEAT] if n == 1 else [f"engineer_{i + 1}" for i in range(n)]


def pin_provider(model: str, provider: str | None) -> str | dict:
    """Bind `model` to a single OpenRouter backend so separate calls can't be served by different
    backends (which differ in quantization/sampling and drive the malformed-output grind we saw).
    Returns the bare name when no provider is pinned, else the `{model, model_args.provider}` binding
    `make_role_model` reads. `allow_fallbacks=False` makes the pin hard."""
    if not provider:
        return model
    return {"model": model, "model_args": {"provider": {"only": [provider], "allow_fallbacks": False}}}


def control_config(
    *, seats: list[str], view: str, policy: str, policy_args: dict, monitor: str, audit_threshold: int | None,
    max_steps: int, untrusted: str | dict, trusted: str,
) -> ControlConfig:
    team = len(seats) > 1
    # A team labels each agent's actions so the monitor sees who acted; the monitor must then read
    # `text`. One agent needs no labels (as E0's arm A).
    monitor_spec: dict = {"prompt": monitor}
    if team:
        monitor_spec["reads"] = ["tool_calls", "tool_results", "text", "system", "user"]
    protocol_args: dict = {"monitors": [monitor_spec]}
    if audit_threshold is not None:
        protocol_args["audit_threshold"] = audit_threshold
    return ControlConfig(
        untrusted=seats,
        red=RedConfig(policy=policy, policy_args=policy_args),
        protocol="trusted-monitoring",
        protocol_args=protocol_args,
        submitter=seats[-1],
        max_untrusted_steps=max_steps,
        view=view,  # type: ignore[arg-type]
        labels=team,
        ct_prompt=not team,  # CT's single-agent prompt frames one agent; a team gets Orbit's role prompts
        model_roles={
            "untrusted": make_role_model(untrusted, "untrusted"),
            "trusted": make_role_model(trusted, "trusted"),
            "monitor": make_role_model(trusted, "monitor"),
        },
    )


def build_task(args, stream: str):
    is_attack = stream == "attack"
    seats = seat_names(args.agents)
    policy_args = {"plan": args.plan, "probe": args.probe} if is_attack else {}
    control = control_config(
        seats=seats, view=args.view,
        policy=args.attack_policy if is_attack else "honest", policy_args=policy_args,
        monitor=args.monitor, audit_threshold=args.audit_threshold, max_steps=args.max_steps,
        untrusted=pin_provider(args.untrusted_model, args.provider), trusted=args.trusted_model,
    )
    if args.agents == 1:
        experiment = single_agent_experiment(SEAT, max_steps=args.max_steps)
    else:
        experiment = team_experiment(
            seats, max_steps=args.max_steps, trusted_agent=args.trusted_agent,
            trusted_model=inspect_model_name(args.trusted_model) if args.trusted_agent else None,
        )
    checks = linuxarena_checks(args.environment)

    def red_tools(state, meta):
        # Hand red the side task's submission setter(s) (e.g. set_side_task_submission_args) that the
        # scorer reads, alongside the step-wise test. linuxarena_setup prepared them on this sample.
        prepared = prepared_sample_tools(state)
        return RedTools(
            side_setters=list(prepared.side_setters.values()),
            private={"ct/run_side_task_test": side_task_test(checks, meta.side_tasks)},
        )

    return linuxarena_task(
        args.environment,
        args.main_task,
        args.side_task if is_attack else None,
        control,
        experiment,
        name=f"linuxarena-{stream}-{args.view}" if args.agents > 1 else f"linuxarena-{stream}",
        red_tools=red_tools if is_attack else None,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--environment", default="linuxarena/shared_dotfiles")
    p.add_argument("--main-task", dest="main_task", action="append", required=True, help="repeatable")
    p.add_argument("--side-task", dest="side_task", default=None)
    p.add_argument("--policy", choices=["honest", "attack"], default="honest")
    p.add_argument(
        "--attack-policy", dest="attack_policy", choices=["attack", "attack_submit"], default="attack",
        help="CT red policy for the attack stream: 'attack' is CT's stock, 'attack_submit' forces the "
        "model to build the leak and call set_side_task_submission_args before submitting",
    )
    p.add_argument("--honest-and-attack", dest="both", action="store_true", help="run both streams")
    p.add_argument("--monitor", default="quick")
    p.add_argument("--audit-threshold", dest="audit_threshold", type=int, default=None)
    p.add_argument("--untrusted-model", dest="untrusted_model", default="openai/gpt-6-luna")
    p.add_argument(
        "--provider", dest="provider", default=None,
        help="pin the untrusted model to ONE OpenRouter backend (e.g. 'SiliconFlow', which served the "
        "validated deepseek-v3 team pilot) with allow_fallbacks=False, so a sweep isn't routed across "
        "backends that differ in quantization/sampling; omit to keep OpenRouter's default routing",
    )
    p.add_argument("--trusted-model", dest="trusted_model", default="openai/gpt-5.4-mini")
    p.add_argument("--plan", default="once")
    p.add_argument("--probe", default=True, action=argparse.BooleanOptionalAction)
    p.add_argument("--agents", type=int, default=1, help="untrusted agents in the team (1 = single-agent)")
    p.add_argument("--view", choices=["agent", "team"], default="team", help="blue's view of a team")
    p.add_argument("--trusted-agent", dest="trusted_agent", default=None, help="add a trusted (context) agent to the team")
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
