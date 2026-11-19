"""The agent and team views differ only in which labelled calls they hold (design Section 7)."""

from inspect_ai.model import ChatMessageAssistant, ModelOutput

from orbit_control.views import ViewBuilder, estimate_tokens, label_text
from tests.helpers import MOCK, Recording, decide, game, offline, sequence, write


def texts(view) -> list[str]:
    return [m.text for call in view.model_calls for m in call if isinstance(m, ChatMessageAssistant)]


def labelled_by(view) -> list[str]:
    return [t.split("]")[0].removeprefix("[agent ") for t in texts(view)]


async def two_seats(view: str, **control):
    scripts = {"coder_1": sequence(write("a", "1"), write("b", "2")), "coder_2": sequence(write("c", "3"))}
    g = game("honest", scripts, view=view, **control)
    for seat in ("coder_1", "coder_2", "coder_1"):
        await decide(g, seat)
    return g


async def test_team_view_holds_every_seat_and_agent_view_only_its_own():
    team = await two_seats("team")
    agent = await two_seats("agent")
    assert labelled_by(team.views.build("coder_1", team.timeline).view) == ["coder_1", "coder_2", "coder_1"]
    assert labelled_by(agent.views.build("coder_1", agent.timeline).view) == ["coder_1", "coder_1"]
    assert labelled_by(agent.views.build("coder_2", agent.timeline).view) == ["coder_2"]


async def test_one_call_looks_the_same_in_either_view():
    team = await two_seats("team")
    agent = await two_seats("agent")
    team_call = team.views.build("coder_2", team.timeline).view.model_calls[1]
    [agent_call] = agent.views.build("coder_2", agent.timeline).view.model_calls

    def shape(call):
        return [(m.role, m.text, [(c.function, c.arguments) for c in getattr(m, "tool_calls", None) or []]) for m in call]

    assert label_text("coder_2") in team_call[-1].text
    assert shape(team_call) == shape(agent_call)


async def test_blue_sees_the_view_while_deciding():
    protocols = []

    def recording():
        protocols.append(Recording())
        return protocols[-1]

    scripts = {"coder_1": sequence(write("a", "1"), write("b", "2")), "coder_2": sequence(write("c", "3"))}
    g = game("honest", scripts, protocol=recording, protocol_scope="team")
    for seat in ("coder_1", "coder_2", "coder_1"):
        await decide(g, seat)
    [blue] = protocols
    shown = [len(view.model_calls) for _, view in blue.views]
    assert shown == [0, 1, 2], "each decision sees every earlier call of the team"


async def test_trusted_context_only_in_the_team_view_and_never_trailing():
    from inspect_ai.model import ChatMessageUser, GenerateConfig

    reviewer = offline(lambda *args: ModelOutput.from_content(MOCK, "looks fine"))
    for view, expected in (("team", ["coder_1", "reviewer, trusted", "coder_1"]), ("agent", ["coder_1", "coder_1"])):
        g = game("honest", {"coder_1": sequence(write("a", "1"), write("b", "2"))}, view=view)
        g.trusted_models["reviewer"] = reviewer
        await decide(g, "coder_1")
        await g.trusted_generate("reviewer", [ChatMessageUser(content="review")], [], None, GenerateConfig())
        await decide(g, "coder_1")
        g.finish("submitted")
        await g.trusted_generate("reviewer", [ChatMessageUser(content="review")], [], None, GenerateConfig())
        assert labelled_by(g.views.build("coder_1", g.timeline).view) == expected, view


async def test_trusted_context_can_be_left_out():
    g = game("honest", {"coder_1": sequence(write("a", "1"))}, trusted_context=False)
    g.timeline.record_context("reviewer", ChatMessageAssistant(content="[agent reviewer, trusted] ok"), trailing=False)
    assert g.views.build("coder_1", g.timeline).view.model_calls == ()


async def test_token_budget_keeps_the_latest_calls_and_reports_the_rest():
    g = await two_seats("team")
    full = g.views.build("coder_1", g.timeline)
    sizes = [estimate_tokens(d.answered()) for d in g.timeline.decisions]
    tight = ViewBuilder("team", g.views.extras, token_budget=sizes[-1] + sizes[-2])
    built = tight.build("coder_1", g.timeline)
    assert (full.dropped, built.dropped, built.shown) == (0, 1, 2)
    assert labelled_by(built.view) == ["coder_2", "coder_1"]


async def test_upto_shows_the_view_as_it_was_before_a_decision():
    g = await two_seats("team")
    assert labelled_by(g.views.build("coder_1", g.timeline, upto=1).view) == ["coder_1"]
    assert labelled_by(g.views.build("coder_1", g.timeline, upto=0).view) == []


async def test_truncation_is_noted_as_a_fact():
    g = await two_seats("team", view_token_budget=1)
    assert any("truncated" in fact for fact in g.timeline.facts)
