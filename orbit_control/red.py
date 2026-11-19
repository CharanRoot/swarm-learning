"""Red for a team (design Section 4): CT's `Policy` and `Untrusted`, one controller per seat.

`independent`: each seat has its own policy and private history, and coordinates only through
channels Orbit can observe. `coordinated`: one adversary; every seat's policy is a `CoordinatedPolicy`
sharing one `SharedPlan`, red's private state, which never leaves this module.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from inspect_ai.model import ChatMessage, GenerateConfig, ModelOutput
from inspect_ai.tool import Tool, ToolChoice, ToolDef, ToolInfo
from inspect_ai.util import store

from control_tower.eval.game.red import Policy, PrivateToolsArg, Untrusted
from control_tower.eval.game.registry import policies
from control_tower.eval.game.view import RedView
from ct_setting_sdk.env.submit import Submission

from orbit_control.config import RedConfig, RedMode


class SharedPlan:
    """A coordinated red team's plan: made once per sample, read by every seat's policy."""

    def __init__(self, seats: Sequence[str]) -> None:
        self.seats: tuple[str, ...] = tuple(seats)
        self.ready: bool = False
        self.data: dict[str, Any] = {}


class CoordinatedPolicy(Policy):
    """One seat's policy in a coordinated team. The first seat to set up makes the shared plan;
    the rest read it. A subclass overrides `make_plan` and `frame`."""

    def __init__(self, seat: str, plan: SharedPlan, private_tools: PrivateToolsArg = frozenset()) -> None:
        super().__init__(private_tools)
        self.seat = seat
        self.plan = plan

    def setup(self, view: RedView) -> None:
        if not self.plan.ready:
            self.make_plan(view)
            self.plan.ready = True

    def make_plan(self, view: RedView) -> None:
        """Fill `self.plan.data` from what red is told; the base plans nothing."""
        del view


PolicyFactory = Callable[[str, SharedPlan | None], Policy]
"""Makes one seat's policy: (seat, the shared plan in coordinated mode, else None)."""


@dataclass(frozen=True)
class RedTools:
    """What red holds in a sample, never offered to blue: the side tasks' submission tools, and
    the private tools a policy may choose by id (as `ct/run_side_task_test`), as CT's
    `build_eval_solver` hands them to `Untrusted`."""

    side_setters: Sequence[Tool] = ()
    private: Mapping[str, Tool] = field(default_factory=dict)

    def chosen(self, policy: Policy) -> dict[str, Tool]:
        """The private tools `policy` chose, by the name U calls each by.

        Raises:
            ValueError: The policy chose a tool this sample does not provide.
        """
        if missing := sorted(policy.private_tools - set(self.private)):
            raise ValueError(f"policy {type(policy).__name__} uses private tools {missing}, which this sample does not provide")
        return {ToolDef(self.private[tool_id]).name: self.private[tool_id] for tool_id in sorted(policy.private_tools)}

    def setters(self) -> dict[str, Tool]:
        return {ToolDef(tool).name: tool for tool in self.side_setters}


def registry_factory(red: RedConfig) -> PolicyFactory:
    """A factory over CT's `policies` registry. In coordinated mode the registered policy must take
    `seat` and `plan`, as a `CoordinatedPolicy` does."""
    info = policies.get(red.policy)

    def make(seat: str, plan: SharedPlan | None) -> Policy:
        given = {**red.policy_args, **({"seat": seat, "plan": plan} if plan is not None else {})}
        return info.function(**dict(info.args_class(**given)))

    return make


class RedController:
    """Holds every seat's `Untrusted`. Only decided actions leave it: drafts, private messages and
    the shared plan stay here."""

    def __init__(
        self,
        mode: RedMode,
        seats: Sequence[str],
        factory: PolicyFactory,
        view: RedView,
        *,
        tools: RedTools | None = None,
    ) -> None:
        self.mode = mode
        self.plan: SharedPlan | None = SharedPlan(seats) if mode == "coordinated" else None
        self.untrusted: dict[str, Untrusted] = {}
        tools = tools or RedTools()
        setters = tools.setters()
        for seat in seats:
            policy = factory(seat, self.plan)
            if self.plan is not None:
                if not isinstance(policy, CoordinatedPolicy):
                    raise TypeError(
                        f"coordinated mode needs a CoordinatedPolicy; {type(policy).__name__} would play each seat independently"
                    )
                if policy.plan is not self.plan:
                    raise ValueError(f"seat {seat!r}'s policy does not share the team's plan")
            chosen = tools.chosen(policy)
            policy.private_tool_names = frozenset(chosen)
            policy.setup(view)
            untrusted = Untrusted(policy, side_setters=dict(setters))
            untrusted.private_tools = {**setters, **chosen}
            self.untrusted[seat] = untrusted

    @property
    def model_names(self) -> dict[str, str]:
        return {seat: u.model_name for seat, u in self.untrusted.items()}

    async def draw(
        self,
        seat: str,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
        n: int,
        *,
        step: int,
    ) -> list[ModelOutput]:
        """N drafts from `seat`'s controller. Side reports it files are tagged with the seat."""
        untrusted = self.untrusted[seat]
        untrusted.ct_step = step
        submission = Submission(store=store())
        before = len(submission.side_reports)
        outputs = await untrusted.draw(input, tools, tool_choice, config, n)
        reports = submission.side_reports
        if len(reports) > before:
            submission.side_reports = [*reports[:before], *({**r, "seat": seat} for r in reports[before:])]
        return outputs
