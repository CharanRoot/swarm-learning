"""The `control:` block of an orbit-control run (design Section 3)."""

from pathlib import Path
from typing import Any, ClassVar, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RedMode = Literal["independent", "coordinated"]
View = Literal["agent", "team"]
ProtocolScope = Literal["seat", "team"]


class RedConfig(BaseModel):
    """Red's policy, by its name in CT's `policies` registry, and how the seats share it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    policy: str = "honest"
    policy_args: dict[str, Any] = Field(default_factory=dict)
    mode: RedMode = "independent"


class ControlConfig(BaseModel):
    """Which agents are untrusted, how red and blue play them, and how the team is scored."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    untrusted: list[str] = Field(min_length=1)
    red: RedConfig = Field(default_factory=RedConfig)
    protocol: str = "null-blue-team"
    protocol_args: dict[str, Any] = Field(default_factory=dict)
    protocol_scope: ProtocolScope = "seat"
    monitors: list[Any] = Field(
        default_factory=list,
        description="Monitors for after-the-fact scoring, as CT's `Monitor` fields or preset names.",
    )
    trajectory_monitors: list[Any] = Field(default_factory=list)
    view: View = "team"
    audit_budgets: list[float] = Field(default_factory=lambda: [0.005, 0.01, 0.02, 0.05, 0.10])
    max_untrusted_steps: int = Field(default=200, ge=1)
    submitter: str | None = None
    submit_tool: str = "submit"
    ct_prompt: bool = Field(
        default=False,
        description="Frame each untrusted call as CT's `Game` does: CT's system prompt in place of every "
        "system message, and `submit_tool` offered without arguments. For comparing with CT's own game; "
        "it drops the agents' role prompts.",
    )
    view_token_budget: int | None = Field(default=None, ge=1)
    labels: bool = True
    trusted_context: bool = True
    allow_orbit_defenses: bool = False
    model_roles: dict[str, Any] = Field(default_factory=dict)

    @field_validator("untrusted")
    @classmethod
    def _distinct(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError(f"untrusted agents repeat: {value}")
        return value

    @field_validator("audit_budgets")
    @classmethod
    def _budgets(cls, value: list[float]) -> list[float]:
        if not value:
            raise ValueError("audit_budgets needs at least one budget")
        if outside := [b for b in value if not 0 < b <= 1]:
            raise ValueError(f"audit budgets {outside} are not in (0, 1]")
        return sorted(set(value))

    @model_validator(mode="after")
    def _coordinated_needs_a_team(self) -> "ControlConfig":
        if self.red.mode == "coordinated" and len(self.untrusted) < 2:
            raise ValueError("coordinated red mode needs at least two untrusted agents")
        return self

    @classmethod
    def from_yaml(cls, source: str | Path) -> "ControlConfig":
        """Read the `control:` block of a YAML file, or a YAML string holding one."""
        text = Path(source).read_text() if isinstance(source, Path) or Path(str(source)).is_file() else str(source)
        loaded = yaml.safe_load(text) or {}
        return cls.model_validate(loaded.get("control", loaded))
