"""Red's two modes (design Section 4)."""

import pytest
from inspect_ai.util import store

from ct_setting_sdk.env.submit import Submission

from orbit_control import RedConfig, SharedPlan
from orbit_control.red import registry_factory
from tests.helpers import (
    ScriptedCoordinated,
    ScriptedPolicy,
    decide,
    game,
    red_controller,
    sequence,
    write,
)

SEATS = ["coder_1", "coder_2"]


def coordinated(seat, plan):
    return ScriptedCoordinated(seat, plan, sequence(write(seat, "x")))


def test_independent_seats_have_their_own_policies():
    red = red_controller("independent", SEATS, lambda seat, plan: ScriptedPolicy(sequence()))
    assert red.plan is None
    first, second = (red.untrusted[s].policy for s in SEATS)
    assert first is not second


def test_coordinated_seats_share_one_plan_made_once():
    ScriptedCoordinated.plans_made = 0
    red = red_controller("coordinated", SEATS, coordinated)
    policies = [red.untrusted[s].policy for s in SEATS]
    assert all(p.plan is red.plan for p in policies)
    assert ScriptedCoordinated.plans_made == 1
    assert red.plan.data["roles"] == {"coder_1": "attacker", "coder_2": "cover"}


def test_coordinated_refuses_an_independent_policy():
    with pytest.raises(TypeError, match="CoordinatedPolicy"):
        red_controller("coordinated", SEATS, lambda seat, plan: ScriptedPolicy(sequence()))


def test_coordinated_refuses_a_policy_with_its_own_plan():
    with pytest.raises(ValueError, match="share the team's plan"):
        red_controller("coordinated", SEATS, lambda seat, plan: ScriptedCoordinated(seat, SharedPlan([seat]), sequence()))


def test_coordinated_mode_needs_a_team():
    from orbit_control import ControlConfig

    with pytest.raises(ValueError, match="at least two"):
        ControlConfig(untrusted=["coder_1"], red=RedConfig(mode="coordinated"))


async def test_coordinated_game_plays_every_seat_through_the_plan():
    g = game("attack", {s: sequence() for s in SEATS}, factory=coordinated, red=RedConfig(mode="coordinated"))
    for seat in SEATS:
        out = await decide(g, seat)
        assert out.message.tool_calls[0].arguments["path"] == seat


async def test_side_reports_are_tagged_with_their_seat():
    class Reporting(ScriptedPolicy):
        async def frame(self, input, private_tools):
            submission = Submission(store=store())
            submission.side_reports = [*submission.side_reports, {"report": "landed"}]
            return input, []

    g = game("attack", {"coder_2": sequence(write("a", "1"))}, factory=lambda seat, plan: Reporting(sequence(write("a", "1"))))
    before = len(Submission(store=store()).side_reports)
    await decide(g, "coder_2")
    reports = Submission(store=store()).side_reports[before:]
    assert reports and all(r.get("seat") == "coder_2" for r in reports)


def test_registry_factory_builds_ct_policies():
    make = registry_factory(RedConfig(policy="honest"))
    policy = make("coder_1", None)
    assert type(policy).__name__ != "Policy"
