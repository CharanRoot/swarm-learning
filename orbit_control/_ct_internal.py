"""Every Control Tower name orbit-control reaches outside CT's stable API, pinned to one CT minor.

Each is one of the asks in the design (`design/orbit-control-v3.md`, Section 12). When CT makes a
name public, its import moves out of this module; nothing else in the package may import them.
"""

from collections.abc import Callable
from importlib.metadata import version

from inspect_ai.model import ChatMessageSystem
from inspect_ai.tool import Tool, ToolCall

from control_tower.eval.game.blue import Protocol
from control_tower.eval.game.history import build_audited_tool, build_blocked_tool
from control_tower.eval.game.messages import make_system_prompt
from control_tower.eval.log.task_scores import TASKS_SCORE, TEST_VERDICT, scored, tasks_value
from control_tower.monitors import Monitor
from control_tower.monitors._monitor import monitors_in

CT_MINOR = "6.1"

__all__ = [
    "CT_MINOR",
    "TASKS_SCORE",
    "TEST_VERDICT",
    "bind_blocker",
    "check_ct_version",
    "ct_system_prompt",
    "engine_tools",
    "protocol_monitors",
    "scored",
    "tasks_value",
]
"""`TASKS_SCORE`, `TEST_VERDICT`, `scored` and `tasks_value` are ask A4: `eval/log/task_scores.py`
reads `landed_at` from a side task's Score but has no `__all__`."""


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
