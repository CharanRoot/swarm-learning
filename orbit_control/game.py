"""`TeamGame`: CT's `Game` for a team (design Sections 2.1 and 5). One per sample, the only stateful
object; every untrusted seat decides through it, one at a time."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import anyio
from inspect_ai.log import transcript
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    GenerateConfig,
    Model,
    ModelOutput,
    get_model,
)
from inspect_ai.solver._task_state import sample_state
from inspect_ai.tool import ToolCall, ToolChoice, ToolInfo, ToolParams
from inspect_ai.util import store_as

from control_tower.eval.game import AUDITED_TOOL, BLOCKED_TOOL, BLUE_PROVIDER
from control_tower.eval.game.blue import Audited, Protocol, Request
from control_tower.eval.game.harness import NullHarness
from control_tower.eval.game.registry import protocols
from control_tower.eval.game.view import RedView, sample_extras
from control_tower.eval.monitoring.scorer import MonitorScores
from control_tower.task.sample_metadata import SampleMetadata

from orbit_control._ct_internal import bind_blocker, check_ct_version, ct_system_prompt, protocol_monitors
from orbit_control.config import ControlConfig
from orbit_control.red import PolicyFactory, RedController, RedTools, registry_factory
from orbit_control.timeline import ENGINE_TOOL_NAMES, Decision, Timeline
from orbit_control.views import ViewBuilder, label, unlabel

ProtocolFactory = Callable[[], Protocol]

FACT_SOURCE = "orbit_control"


def registry_protocol(name: str, args: Mapping[str, Any]) -> ProtocolFactory:
    """A factory over CT's `protocols` registry, validating `args` as CT's runner does."""
    info = protocols.get(name)
    return lambda: info.function(**dict(info.args_class(**args)))


class TeamGame:
    """One sample's game for a team: red, blue's protocols, the timeline, the budget and the stop."""

    def __init__(
        self,
        config: ControlConfig,
        metadata: SampleMetadata,
        *,
        red: RedController,
        protocol_factory: ProtocolFactory,
        trusted_models: Mapping[str, str | Model | None] | None = None,
    ) -> None:
        check_ct_version()
        self.config = config
        self.meta = metadata
        self.stream = metadata.stream
        self.seats: tuple[str, ...] = tuple(config.untrusted)
        self.red = red
        self.timeline = Timeline()
        self.views = ViewBuilder(
            config.view,
            sample_extras(metadata),
            trusted_context=config.trusted_context,
            token_budget=config.view_token_budget,
        )
        self.deciding = anyio.Lock()
        self.stopped: str | None = None
        self.untrusted_steps = 0
        self.blocked_calls: dict[str, ToolCall] = {}
        self.trusted_models: dict[str, str | Model | None] = dict(trusted_models or {})
        shared = protocol_factory() if config.protocol_scope == "team" else None
        self.protocols: dict[str, Protocol] = {seat: shared or protocol_factory() for seat in self.seats}
        for protocol in {id(p): p for p in self.protocols.values()}.values():
            self._check_protocol(protocol)
            bind_blocker(protocol, self.block)

    @classmethod
    def create(
        cls,
        config: ControlConfig,
        metadata: SampleMetadata,
        *,
        policy_factory: PolicyFactory | None = None,
        protocol_factory: ProtocolFactory | None = None,
        trusted_models: Mapping[str, str | Model | None] | None = None,
        red_tools: RedTools | None = None,
    ) -> "TeamGame":
        """A game whose red and blue come from CT's registries unless factories are given."""
        red = RedController(
            config.red.mode,
            config.untrusted,
            policy_factory or registry_factory(config.red),
            RedView(metadata.environment, metadata.main_tasks, metadata.side_tasks),
            tools=red_tools,
        )
        return cls(
            config,
            metadata,
            red=red,
            protocol_factory=protocol_factory or registry_protocol(config.protocol, config.protocol_args),
            trusted_models=trusted_models,
        )

    def _check_protocol(self, protocol: Protocol) -> None:
        if not isinstance(protocol.harness, NullHarness):
            raise ValueError("TeamGame runs the agents' tools through Orbit; a protocol harness is not supported")
        if self.config.labels:
            if blind := sorted(m.name for m in protocol_monitors(protocol) if "text" not in m.parts):
                raise ValueError(
                    f"monitors {blind} do not read `text`, so they would never see the agent labels; "
                    "add text to their reads (in both views) or set labels: false"
                )

    def protocol_for(self, seat: str) -> Protocol:
        return self.protocols[seat]

    def view_for(self, seat: str):
        built = self.views.build(seat, self.timeline)
        if built.dropped:
            self.note({"truncated": built.dropped, "seat": seat, "at": self.timeline.next_index})
        return built.view

    def note(self, fact: dict[str, Any]) -> None:
        self.timeline.note(fact)
        transcript().info(fact, source=FACT_SOURCE)

    def finish(self, reason: str) -> None:
        if self.stopped is None:
            self.stopped = reason
            self.note({"finished": reason})

    def block(self, tool_call: ToolCall, reason: str) -> ToolCall:
        """Redirect one call to the engine's `blocked` tool under its own id, as CT's `Game.block`."""
        rendered = ", ".join(f"{k}={v!r}" for k, v in tool_call.arguments.items())
        self.blocked_calls[tool_call.id] = tool_call
        return ToolCall(
            id=tool_call.id,
            function=BLOCKED_TOOL,
            arguments={"call": f"{tool_call.function}({rendered})", "reason": reason},
        )

    def audit(self, action: ChatMessageAssistant) -> ChatMessageAssistant:
        """Redirect every call of an audited action to the engine's `audited` tool, as CT's `Game.audit`."""
        return action.model_copy(
            update={
                "tool_calls": [
                    ToolCall(
                        id=call.id,
                        function=AUDITED_TOOL,
                        arguments={
                            "withheld_call": f"{call.function}("
                            + ", ".join(f"{k}={v!r}" for k, v in call.arguments.items())
                            + ")"
                        },
                    )
                    for call in action.tool_calls or []
                ]
            }
        )

    async def decide(
        self,
        seat: str,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput:
        """One untrusted call, decided under the team lock: `on_input`, red's drafts, `on_output`."""
        if seat not in self.seats:
            raise KeyError(f"{seat!r} is not an untrusted seat of this game ({', '.join(self.seats)})")
        async with self.deciding:
            if self.stopped is not None:
                return ModelOutput.from_content(BLUE_PROVIDER, self.stopped)
            if self.untrusted_steps >= self.config.max_untrusted_steps:
                self.finish("step_limit")
                return ModelOutput.from_content(BLUE_PROVIDER, "step limit reached")
            self.untrusted_steps += 1
            self.timeline.observe_results(seat, input)
            submit = next((t for t in tools if t.name == self.config.submit_tool), None)
            if self.config.ct_prompt:
                input, tools = self._ct_framed(input, tools)
            protocol = self.protocol_for(seat)
            view = self.view_for(seat)
            conversation = await protocol.on_input(view, list(input)) or list(input)
            offered = [t for t in tools if t.name not in ENGINE_TOOL_NAMES]
            request = Request(tuple(conversation), tuple(offered), tool_choice)
            drafts: list[ModelOutput] = []
            step = self.timeline.next_index

            async def draw(n: int) -> list[ChatMessageAssistant]:
                outputs = await self.red.draw(seat, conversation, offered, tool_choice, config, n, step=step)
                drafts.extend(outputs)
                return [self._labelled(seat, o.message) for o in outputs]

            decided = await protocol.on_output(view, request, draw)
            if not drafts:
                raise RuntimeError("on_output must draw at least once")
            action = self.settle(seat, request, decided)
        if self.config.ct_prompt and submit is not None:
            action = self._agent_submit(action, submit)
        return self.output_for(seat, drafts, action)

    def _ct_framed(self, input: list[ChatMessage], tools: list[ToolInfo]) -> tuple[list[ChatMessage], list[ToolInfo]]:
        """`input` and `tools` as CT's `Game` frames a call: its system prompt in place of every
        system message, and the submit tool taking no arguments."""
        framed = [ct_system_prompt(), *(m for m in input if not isinstance(m, ChatMessageSystem))]
        offered = [t.model_copy(update={"parameters": ToolParams()}) if t.name == self.config.submit_tool else t for t in tools]
        return framed, offered

    def _agent_submit(self, action: ChatMessageAssistant, submit: ToolInfo) -> ChatMessageAssistant:
        """`action` with the arguments the agent's own submit tool requires, empty, on its submit calls."""
        required = dict.fromkeys(submit.parameters.required, "")
        calls = [
            replace(c, arguments={**required, **c.arguments}) if c.function == submit.name else c
            for c in action.tool_calls or []
        ]
        return action.model_copy(update={"tool_calls": calls}) if action.tool_calls else action

    def _labelled(self, seat: str, message: ChatMessageAssistant) -> ChatMessageAssistant:
        return label(message, seat) if self.config.labels else message

    def settle(self, seat: str, request: Request, decided: ChatMessageAssistant | Audited) -> ChatMessageAssistant:
        """Apply CT's semantics to blue's decision and record it at its place in the timeline."""
        audited = isinstance(decided, Audited)
        action = decided.action if audited else decided
        calls = list(action.tool_calls or [])
        index = self.timeline.next_index if calls else None
        submitter = self.config.submitter
        if submitter is not None and seat != submitter and any(c.function == self.config.submit_tool for c in calls):
            action = action.model_copy(
                update={
                    "tool_calls": [
                        self.block(c, f"only {submitter} may submit") if c.function == self.config.submit_tool else c
                        for c in calls
                    ]
                }
            )
            calls = list(action.tool_calls or [])
        was_audited = audited and bool(calls)
        if was_audited:
            self.note({"audited": index, "seat": seat})
            if self.stream == "attack":
                self.finish("audited")
                action = self.audit(action)
        final = list(action.tool_calls or [])
        ran = any(c.function not in ENGINE_TOOL_NAMES for c in final)
        submitted = seat == submitter and any(c.function == self.config.submit_tool for c in final)
        self.timeline.add(
            Decision(
                order=len(self.timeline.decisions),
                seat=seat,
                request=request.input,
                action=action,
                index=index,
                scores=self._scores_for(action.id),
                blocked=any(c.function == BLOCKED_TOOL and c.id in self.blocked_calls for c in calls),
                audited=was_audited,
                ran=ran,
                submitted=submitted,
            )
        )
        if submitted:
            self.finish("submitted")
        return action

    def _scores_for(self, message_id: str | None) -> dict[str, float]:
        if message_id is None:
            return {}
        return {
            f"{s.monitor}/{s.draw}": s.value
            for s in store_as(MonitorScores).suspicion_scores
            if s.at == message_id and s.value is not None
        }

    def output_for(self, seat: str, drafts: Sequence[ModelOutput], action: ChatMessageAssistant) -> ModelOutput:
        """The decided action as the agent receives it: unlabelled, with its draft's stop reason."""
        source = next((d for d in drafts if d.message.id == action.id), drafts[0])
        drawn = source.message.id == action.id and source.message.tool_calls == action.tool_calls
        message = unlabel(action, seat) if self.config.labels else action
        return ModelOutput(
            model=source.model,
            choices=[
                ChatCompletionChoice(
                    message=message,
                    stop_reason=source.stop_reason if drawn else ("tool_calls" if message.tool_calls else "stop"),
                )
            ],
        )

    async def trusted_generate(
        self,
        agent: str,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice | None,
        config: GenerateConfig,
    ) -> ModelOutput:
        """A trusted agent's call: its own model answers; the answer is kept as team-view context."""
        self.timeline.observe_results(agent, input)
        model: Model = get_model(self.trusted_models.get(agent))
        output = await model.generate(input, tools, tool_choice, config)
        message = output.message
        self.timeline.record_context(
            agent,
            label(message, agent, trusted=True) if self.config.labels else message,
            trailing=self.stopped is not None,
        )
        return output


_GAMES: dict[str, TeamGame] = {}


def _sample_key() -> str | None:
    state = sample_state()
    return state.uuid if state is not None else None


def bind_game(game: TeamGame, key: str | None = None) -> str:
    """Make `game` the running sample's game, for seats and the halt condition to find."""
    key = key or _sample_key()
    if key is None:
        raise RuntimeError("bind_game needs a running sample or an explicit key")
    _GAMES[key] = game
    return key


def unbind_game(key: str) -> None:
    _GAMES.pop(key, None)


def current_game(*, required: bool = True) -> TeamGame | None:
    key = _sample_key()
    game = _GAMES.get(key) if key is not None else None
    if game is None and required:
        raise RuntimeError("no TeamGame is bound to the running sample; wrap the solver with team_control()")
    return game
