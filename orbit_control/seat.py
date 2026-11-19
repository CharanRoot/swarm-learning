"""The models Orbit agents get under orbit-control (design Section 6).

`orbit-control/<agent>` is an untrusted agent's base model: every call goes to its sample's
`TeamGame`. `orbit-control-context/<agent>` is a trusted agent's: its own model answers, and the
answer is kept as team-view context. Inspect memoizes models across samples, so each call looks its
game up for the running sample unless one was bound at construction.
"""

from inspect_ai.model import ChatMessage, GenerateConfig, Model, ModelAPI, ModelOutput, modelapi
from inspect_ai.tool import ToolChoice, ToolInfo

from orbit_control.game import TeamGame, current_game
from orbit_control.views import CHARS_PER_TOKEN

SEAT_PROVIDER = "orbit-control"
CONTEXT_PROVIDER = "orbit-control-context"


class _GameModel(ModelAPI):
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),
        game: TeamGame | None = None,
        **model_args: object,
    ) -> None:
        del model_args
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key, config=config)
        self.agent = model_name
        self._game = game

    @property
    def game(self) -> TeamGame:
        game = self._game or current_game()
        assert game is not None
        return game

    async def count_text_tokens(self, text: str) -> int:
        # Neither model has a tokenizer of its own; never download one.
        return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


@modelapi(name=SEAT_PROVIDER)
class Seat(_GameModel):
    """An untrusted agent's model: no state beyond its agent name."""

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        return await self.game.decide(self.agent, input, tools, tool_choice, config)


@modelapi(name=CONTEXT_PROVIDER)
class ContextRecorder(_GameModel):
    """A trusted agent's model: answered by the agent's configured model, recorded as context."""

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        return await self.game.trusted_generate(self.agent, input, tools, tool_choice, config)


def seat_model(game: TeamGame, agent: str) -> Model:
    """`agent`'s seat bound to `game`, as an Inspect `Model`: for runs outside Orbit and for tests."""
    return Model(Seat(agent, game=game), GenerateConfig())
