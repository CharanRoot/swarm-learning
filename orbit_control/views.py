"""Blue's view of the team (design Section 7): the same labelled calls, filtered by seat or not."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ContentText

from control_tower.eval.game.view import BlueView

from orbit_control.config import View
from orbit_control.timeline import ContextCall, Decision, Timeline

CHARS_PER_TOKEN = 4


def label_text(agent: str, *, trusted: bool = False) -> str:
    return f"[agent {agent}{', trusted' if trusted else ''}]"


def label(message: ChatMessageAssistant, agent: str, *, trusted: bool = False) -> ChatMessageAssistant:
    """`message` with its agent's label as its first text part. Keeps the id, so blue's choice of a
    labelled draft still names the draft."""
    tag = ContentText(text=label_text(agent, trusted=trusted))
    content = message.content
    if isinstance(content, str):
        parts = [ContentText(text=content)] if content else []
    else:
        parts = list(content)
    return message.model_copy(update={"content": [tag, *parts]})


def unlabel(message: ChatMessageAssistant, agent: str) -> ChatMessageAssistant:
    """`message` without the label `label` added, as the agent's own conversation should hold it."""
    content = message.content
    if isinstance(content, str) or not content:
        return message
    first = content[0]
    if not (isinstance(first, ContentText) and first.text == label_text(agent)):
        return message
    rest = list(content[1:])
    if not rest:
        return message.model_copy(update={"content": ""})
    if len(rest) == 1 and isinstance(rest[0], ContentText):
        return message.model_copy(update={"content": rest[0].text})
    return message.model_copy(update={"content": rest})


def estimate_tokens(messages: Sequence[ChatMessage]) -> int:
    """A provider-free size estimate: text and tool-call arguments at four characters per token."""
    chars = 0
    for message in messages:
        chars += len(message.text)
        if isinstance(message, ChatMessageAssistant):
            chars += sum(len(call.function) + len(json.dumps(call.arguments)) for call in message.tool_calls or [])
    return (chars + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


@dataclass(frozen=True)
class BuiltView:
    view: BlueView
    shown: int
    dropped: int


class ViewBuilder:
    """Builds `BlueView`s from the timeline. The two views differ only in which calls they include."""

    def __init__(
        self,
        mode: View,
        extras: Mapping[str, Any],
        *,
        trusted_context: bool = True,
        token_budget: int | None = None,
    ) -> None:
        self.mode = mode
        self.extras = dict(extras)
        self.trusted_context = trusted_context
        self.token_budget = token_budget

    def calls(self, seat: str, timeline: Timeline, *, upto: int | None = None) -> list[Decision | ContextCall]:
        """The calls `seat`'s view holds, in timeline order; `upto` stops before that decision."""
        decisions = timeline.decisions if upto is None else timeline.decisions[:upto]
        shown: list[Decision | ContextCall] = []
        context = [c for c in timeline.context if not c.trailing] if self.mode == "team" and self.trusted_context else []
        for order, decision in enumerate(decisions):
            shown += [c for c in context if c.after == order]
            if self.mode == "team" or decision.seat == seat:
                shown.append(decision)
        shown += [c for c in context if c.after == len(decisions)]
        return shown

    def build(self, seat: str, timeline: Timeline, *, upto: int | None = None) -> BuiltView:
        calls = self.calls(seat, timeline, upto=upto)
        model_calls = [c.model_call() if isinstance(c, Decision) else c.answered() for c in calls]
        dropped = 0
        if self.token_budget is not None:
            kept: list[tuple[ChatMessage, ...]] = []
            used = 0
            for call, model_call in zip(reversed(calls), reversed(model_calls), strict=True):
                size = estimate_tokens(call.answered())
                if used + size > self.token_budget:
                    break
                kept.insert(0, model_call)
                used += size
            dropped = len(model_calls) - len(kept)
            model_calls = kept
        return BuiltView(BlueView(self.extras, tuple(model_calls)), shown=len(model_calls), dropped=dropped)
