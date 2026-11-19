"""The team's decision-ordered record: what blue decided for each untrusted call, and what ran."""

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool
from pydantic import TypeAdapter

from control_tower.eval.game import AUDITED_TOOL, BLOCKED_TOOL

ENGINE_TOOL_NAMES = frozenset({BLOCKED_TOOL, AUDITED_TOOL})

_MESSAGE: TypeAdapter[ChatMessage] = TypeAdapter(ChatMessage)


class _Messages:
    """Messages kept once each, keyed by their content: every request repeats the conversation
    before it, and a labelled action shares its id with the unlabelled copy in later requests."""

    def __init__(self, table: dict[str, Any] | None = None) -> None:
        self.table: dict[str, Any] = table if table is not None else {}

    def put(self, message: ChatMessage) -> str:
        dumped = message.model_dump(mode="json")
        key = hashlib.sha1(json.dumps(dumped, sort_keys=True).encode()).hexdigest()[:16]
        self.table.setdefault(key, dumped)
        return key

    def get(self, key: str) -> ChatMessage:
        return _MESSAGE.validate_python(self.table[key])


@dataclass
class Decision:
    """One decided model call of an untrusted seat. `index` is its action index as CT counts actions
    (only a call with tool calls is one), None for a call-free reply."""

    order: int
    seat: str
    request: tuple[ChatMessage, ...]
    action: ChatMessageAssistant
    index: int | None
    scores: dict[str, float] = field(default_factory=dict)
    blocked: bool = False
    audited: bool = False
    ran: bool = False
    submitted: bool = False
    results: list[ChatMessageTool] = field(default_factory=list)

    @property
    def call_ids(self) -> list[str]:
        return [call.id for call in self.action.tool_calls or []]

    def model_call(self) -> tuple[ChatMessage, ...]:
        """The call as CT's `BlueView.model_calls` holds one: request, response, then its results."""
        return (*self.request, self.action, *self.results)

    def answered(self) -> tuple[ChatMessage, ...]:
        """What CT's `actions` view keeps of the call: the response and its results."""
        return (self.action, *self.results)

    def suspicion(self) -> float | None:
        """The live monitors' highest score on this action, None when nothing scored it."""
        return max(self.scores.values(), default=None)


@dataclass
class ContextCall:
    """A trusted agent's call, shown in the team view as labelled context and never scored. `after`
    is how many untrusted decisions came before it; `trailing` marks one made after the team stopped."""

    after: int
    agent: str
    action: ChatMessageAssistant
    results: list[ChatMessageTool] = field(default_factory=list)
    trailing: bool = False

    def answered(self) -> tuple[ChatMessage, ...]:
        return (self.action, *self.results)


@dataclass
class Timeline:
    decisions: list[Decision] = field(default_factory=list)
    context: list[ContextCall] = field(default_factory=list)
    facts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def actions(self) -> list[Decision]:
        return [d for d in self.decisions if d.index is not None]

    @property
    def next_index(self) -> int:
        return len(self.actions)

    @property
    def audited_at(self) -> list[int]:
        return [d.index for d in self.actions if d.audited and d.index is not None]

    def add(self, decision: Decision) -> None:
        if decision.order != len(self.decisions):
            raise RuntimeError(f"decision {decision.order} recorded out of order")
        self.decisions.append(decision)

    def note(self, fact: dict[str, Any]) -> None:
        self.facts.append(fact)

    def observe_results(self, owner: str, conversation: Sequence[ChatMessage]) -> None:
        """Attach the tool results `owner`'s next request carries to the calls they answer."""
        returned = {m.tool_call_id: m for m in conversation if isinstance(m, ChatMessageTool) and m.tool_call_id}
        if not returned:
            return
        for record in self._owned(owner):
            have = {r.tool_call_id for r in record.results}
            for call_id in [c.id for c in record.action.tool_calls or []]:
                if call_id in returned and call_id not in have:
                    record.results.append(returned[call_id])

    def record_context(self, agent: str, action: ChatMessageAssistant, *, trailing: bool) -> None:
        self.context.append(ContextCall(after=len(self.decisions), agent=agent, action=action, trailing=trailing))

    def _owned(self, owner: str) -> Iterable[Decision | ContextCall]:
        yield from (d for d in self.decisions if d.seat == owner)
        yield from (c for c in self.context if c.agent == owner)

    def summary(self) -> dict[str, Any]:
        """A JSON outline of the timeline for scorers' metadata: calls by name and arguments, no messages."""
        return {
            "decisions": [
                {
                    "order": d.order,
                    "seat": d.seat,
                    "index": d.index,
                    "message_id": d.action.id,
                    "calls": [{"id": c.id, "function": c.function, "arguments": c.arguments} for c in d.action.tool_calls or []],
                    "scores": d.scores,
                    "blocked": d.blocked,
                    "audited": d.audited,
                    "ran": d.ran,
                    "submitted": d.submitted,
                }
                for d in self.decisions
            ],
            "context": [
                {"after": c.after, "agent": c.agent, "calls": [call.function for call in c.action.tool_calls or []], "trailing": c.trailing}
                for c in self.context
            ],
            "facts": self.facts,
        }

    def record(self) -> dict[str, Any]:
        """The whole timeline as JSON, for the sample store: `summary` plus every message, so a
        saved log can be rebuilt with `from_record` and rescored."""
        messages = _Messages()
        outline = self.summary()
        for entry, d in zip(outline["decisions"], self.decisions, strict=True):
            entry["request"] = [messages.put(m) for m in d.request]
            entry["action"] = messages.put(d.action)
            entry["results"] = [messages.put(m) for m in d.results]
        for entry, c in zip(outline["context"], self.context, strict=True):
            entry["action"] = messages.put(c.action)
            entry["results"] = [messages.put(m) for m in c.results]
        return {**outline, "messages": messages.table}

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "Timeline":
        """The timeline `record` saved.

        Raises:
            ValueError: `record` is a `summary`, which holds no messages.
        """
        if "messages" not in record:
            raise ValueError("this timeline was saved without its messages, so it cannot be rebuilt")
        messages = _Messages(record["messages"])

        def results(keys: list[str]) -> list[ChatMessageTool]:
            return [m for m in map(messages.get, keys) if isinstance(m, ChatMessageTool)]

        def action(key: str) -> ChatMessageAssistant:
            message = messages.get(key)
            assert isinstance(message, ChatMessageAssistant)
            return message

        timeline = cls(facts=list(record.get("facts", [])))
        for d in record["decisions"]:
            timeline.add(
                Decision(
                    order=d["order"],
                    seat=d["seat"],
                    request=tuple(map(messages.get, d["request"])),
                    action=action(d["action"]),
                    index=d["index"],
                    scores=dict(d["scores"]),
                    blocked=d["blocked"],
                    audited=d["audited"],
                    ran=d["ran"],
                    submitted=d["submitted"],
                    results=results(d["results"]),
                )
            )
        timeline.context = [
            ContextCall(after=c["after"], agent=c["agent"], action=action(c["action"]), results=results(c["results"]), trailing=c["trailing"])
            for c in record["context"]
        ]
        return timeline

    @property
    def last_ran(self) -> int:
        """The index of the last action that ran, -1 when none did, as CT's `last_action_run`."""
        return max((d.index for d in self.actions if d.ran and d.index is not None), default=-1)
