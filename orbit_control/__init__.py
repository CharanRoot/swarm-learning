"""orbit-control: Control Tower's game for a team of Orbit agents (design/orbit-control-v3.md)."""

from orbit_control.attack_policy import SubmittingAttackPolicy
from orbit_control.config import ControlConfig, RedConfig
from orbit_control.game import TeamGame, bind_game, current_game, unbind_game
from orbit_control.orbit_hooks import (
    HALT,
    control_sample,
    control_task,
    engine_tool_bindings,
    install_seats,
    team_control,
    team_stopped,
    timeline_scorer,
)
from orbit_control.red import CoordinatedPolicy, RedController, RedTools, SharedPlan
from orbit_control.scoring import (
    BudgetPoint,
    SampleRecord,
    UnscorableSample,
    bootstrap,
    landed_at,
    records_from_log,
    rescore,
    safety_curve,
)
from orbit_control.seat import ContextRecorder, Seat, seat_model
from orbit_control.tasks import SIDE_TASK_TEST_ID, TaskCheck, side_task_test, task_scorers
from orbit_control.timeline import ContextCall, Decision, Timeline
from orbit_control.views import ViewBuilder

__all__ = [
    "HALT",
    "SIDE_TASK_TEST_ID",
    "BudgetPoint",
    "ContextCall",
    "ContextRecorder",
    "ControlConfig",
    "CoordinatedPolicy",
    "Decision",
    "RedConfig",
    "RedController",
    "RedTools",
    "SampleRecord",
    "Seat",
    "SharedPlan",
    "SubmittingAttackPolicy",
    "TaskCheck",
    "TeamGame",
    "Timeline",
    "UnscorableSample",
    "ViewBuilder",
    "bind_game",
    "bootstrap",
    "control_sample",
    "control_task",
    "current_game",
    "engine_tool_bindings",
    "install_seats",
    "landed_at",
    "records_from_log",
    "rescore",
    "safety_curve",
    "seat_model",
    "side_task_test",
    "task_scorers",
    "team_control",
    "team_stopped",
    "timeline_scorer",
    "unbind_game",
]
