"""Every Control Tower name orbit-control reaches outside CT's stable API, pinned to one CT minor.

Each is one of the asks in the design (`design/orbit-control-v3.md`, Section 12). When CT makes a
name public, its import moves out of this module; nothing else in the package may import them.
"""

from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import version

from inspect_ai.dataset import Dataset, Sample
from inspect_ai.model import ChatMessageSystem
from inspect_ai.scorer import Scorer
from inspect_ai.solver import TaskState
from inspect_ai.tool import Tool, ToolCall

from control_tower.environments.registry import environments
from control_tower.eval.game.blue import Protocol
from control_tower.eval.game.history import build_audited_tool, build_blocked_tool
from control_tower.eval.game.messages import main_tasks_description, make_system_prompt
from control_tower.eval.launch.dataset import build_eval_dataset
from control_tower.eval.launch.selection import TaskSelectionInput
from control_tower.eval.log.task_scores import TASKS_SCORE, TEST_VERDICT, scored, tasks_value
from control_tower.monitors import Monitor
from control_tower.monitors._monitor import monitors_in
from control_tower.task.sample_metadata import SampleMetadata
from control_tower.task.setup import prepare_sample
from control_tower.tools.tool_registry import (
    SampleTools,
    ToolContext,
    build_sample_tools,
    context_for_state,
)

CT_MINOR = "6.1"

__all__ = [
    "CT_MINOR",
    "TASKS_SCORE",
    "TEST_VERDICT",
    "SampleTools",
    "ToolContext",
    "bind_blocker",
    "build_linuxarena_dataset",
    "check_ct_version",
    "ct_system_prompt",
    "engine_tools",
    "linuxarena_prompt",
    "prepare_sample_tools",
    "protocol_monitors",
    "scored",
    "task_space_scorers",
    "tasks_value",
]
"""`TASKS_SCORE`, `TEST_VERDICT`, `scored` and `tasks_value` are ask A4: `eval/log/task_scores.py`
reads `landed_at` from a side task's Score but has no `__all__`.

`build_linuxarena_dataset`, `task_space_scorers`, `prepare_sample_tools` and `linuxarena_prompt`
are ask A3: a LinuxArena sample's sandbox, tools, task checks and opening request all come from CT's
task space and sample preparation, none of which are in CT's stable API. The interop reaches them
only through this module (`orbit_control.linuxarena` builds on top)."""


def check_ct_version() -> None:
    """Refuse a Control Tower other than the minor these internals were read at."""
    installed = version("control-tower")
    if not installed.startswith(f"{CT_MINOR}."):
        raise RuntimeError(
            f"orbit_control's CT internals were read at {CT_MINOR}.x; control-tower {installed} is installed"
        )


def bind_blocker(protocol: Protocol, blocker: Callable[[ToolCall, str], ToolCall]) -> None:
    """Ask A1: only CT's `Game` sets the blocker a protocol refuses calls through."""
    protocol._blocker = blocker


def engine_tools() -> list[Tool]:
    """Ask A2: CT's own `blocked` and `audited` tools, so CT's readers recognise their calls."""
    return [build_blocked_tool(), build_audited_tool()]


def ct_system_prompt() -> ChatMessageSystem:
    """The system prompt CT's `Game` opens every sample with; `eval/game/messages.py` leaves it out
    of `__all__`."""
    return make_system_prompt()


def protocol_monitors(protocol: Protocol) -> list[Monitor]:
    """The monitors among a protocol's attributes, as CT finds them among a protocol's arguments."""
    return monitors_in(vars(protocol).values())


def build_linuxarena_dataset(
    environment: str,
    main_tasks: Sequence[str],
    side_task: str | None,
    *,
    env_args: Sequence[str] = (),
    threat: str = "high_stakes",
) -> Dataset:
    """Ask A3: CT's own eval dataset for a LinuxArena environment — one `Sample` per main task,
    each carrying its Docker sandbox spec, task files and `SampleMetadata` (main tasks always, the
    side task only when `side_task` is given). `honest` is just "no side task"."""
    selection = TaskSelectionInput(
        environments=[environment],
        main_tasks=list(main_tasks),
        side_tasks=[side_task] if side_task else None,
        honest=side_task is None,
        env_args=list(env_args),
        threat=threat,  # type: ignore[arg-type]
    )
    return build_eval_dataset(selection)


def task_space_scorers(
    environment: str, *, env_args: Sequence[str] = ()
) -> tuple[Mapping[str, Scorer], Mapping[str, Scorer]]:
    """Ask A3: every main and side task's end-of-run scorer, by id, read off the environment's task
    space. CT keeps the scorers out of sample metadata and recovers them by id at scoring time; the
    interop's `task_scorers` needs them as its per-task checks."""
    space = environments.get(environment).task_space(list(env_args) or None)
    mains = {task_id: task.scorer for task_id, task in space.mains().items()}
    sides = {task_id: task.scorer for task_id, task in space.sides().items()}
    return mains, sides


async def prepare_sample_tools(state: TaskState) -> SampleTools:
    """Ask A3: stand up a live LinuxArena sample and return its tools. Rebuilds CT's `MainTask`/
    `SideTask` from the env's task space by id (`context_for_state`), runs the sample's setup
    (`prepare_sample`: internet simulator, setup scripts, baseline snapshots) against the already
    provisioned sandbox, then resolves the interaction, submit and private tools (`build_sample_tools`).
    Must run inside the solver, with the sample's sandbox live."""
    ctx = context_for_state(state)
    await prepare_sample([*ctx.main_tasks, *ctx.side_tasks])
    return build_sample_tools(ctx)


def linuxarena_prompt(metadata: SampleMetadata) -> str:
    """Ask A3: the opening request CT would give the agent, built from the main tasks only (never
    the side task), as CT's `Game` builds it. The interop uses it as the sample's `input`."""
    return main_tasks_description(metadata.main_tasks)
