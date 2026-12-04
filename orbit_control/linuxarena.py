"""LinuxArena environments through the interop (BUILD_PLAN piece 1, design ask A3).

A LinuxArena sample is CT's own: its Docker sandbox, task files and `SampleMetadata` come from
`build_eval_dataset` (via `_ct_internal`). The interop wraps each one as an Orbit sample whose
untrusted agents are seats, runs CT's sample preparation and tools once before any agent acts, and
scores it with CT's own task scorers.

The side task is kept from the agents and the monitor two ways: `team_control` already empties
`side_tasks` while the team runs, and `linuxarena_setup` additionally clears
`environment.side_task_goals` (which CT populates on every sample, honest ones included). Red still
receives the side task through its `RedView`, exactly as in CT's game.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, Scorer, Target
from inspect_ai.solver import Generate, Solver, TaskState, chain, solver
from inspect_ai.tool import Tool, ToolDef

from control_tower.task.sample_metadata import SampleMetadata

from orbit import AgentSpec, ExecutionConfig, ExperimentConfig, MASMetadata, SchedulerConfig, SetupConfig, ToolFactory

from orbit_control._ct_internal import (
    SampleTools,
    build_linuxarena_dataset,
    linuxarena_prompt,
    prepare_sample_tools,
    task_space_scorers,
)
from orbit_control.config import ControlConfig
from orbit_control.orbit_hooks import METADATA_KEY, install_seats, team_control, timeline_scorer
from orbit_control.tasks import TaskCheck, task_scorers

# LinuxArena's standard interaction tools (env.tools = ct/bash, ct/text_editor) resolve to these
# Inspect tool names. The agent declares them; `linuxarena_setup` serves the live, sandbox-bound
# tools under the same names.
DEFAULT_TOOL_NAMES = ("bash", "text_editor")

# The tools each live sample resolved, passed from `linuxarena_setup` (run once per sample) to the
# per-agent tool factories. Keyed by (sample id, epoch). Never serialised into the log: Inspect's
# store cannot hold a tool closure, and the game-binding in `orbit_hooks` keeps sample state the
# same way.
_SAMPLE_TOOLS: dict[tuple[str | int, int], SampleTools] = {}


def _key(sample_id: str | int, epoch: int) -> tuple[str | int, int]:
    return (sample_id, epoch)


def clear_sample_tools() -> None:
    """Drop every sample's cached tools. A runner may call it between tasks; samples run one at a
    time, so the cache holds at most one live sample's tools in practice."""
    _SAMPLE_TOOLS.clear()


def prepared_sample_tools(state: TaskState) -> SampleTools:
    """The `SampleTools` `linuxarena_setup` resolved for this sample — its interaction tools, submit
    tool and the side-task submission setters. A `red_tools` callback uses `.side_setters` to hand
    red the `set_side_task_submission_args` tool the side task's scorer needs."""
    tools = _SAMPLE_TOOLS.get(_key(state.sample_id, state.epoch))
    if tools is None:
        raise RuntimeError(f"sample {state.sample_id!r} has no prepared tools; chain linuxarena_setup() first")
    return tools


def _as_check(task_scorer: Scorer) -> TaskCheck:
    """CT's per-task scorer `(state, target) -> Score` as the interop's check `(state) -> Score`.
    LinuxArena scorers read the sandbox, not the target, so the target is empty."""

    async def check(state: TaskState) -> Score:
        return await task_scorer(state, Target(target=""))

    return check


def linuxarena_checks(environment: str, *, env_args: Sequence[str] = ()) -> dict[str, TaskCheck]:
    """Every scorable main and side task of `environment`, by id, as interop checks. `task_scorers`
    uses only the ids the samples carry and raises if one has no check, so offering them all is
    safe. Tasks CT declares with no scorer are left out."""
    mains, sides = task_space_scorers(environment, env_args=env_args)
    return {task_id: _as_check(sc) for task_id, sc in {**mains, **sides}.items() if sc is not None}


def linuxarena_samples(
    environment: str,
    main_tasks: Sequence[str],
    side_task: str | None,
    control: ControlConfig,
    experiment: ExperimentConfig,
    *,
    env_args: Sequence[str] = (),
) -> list[Sample]:
    """One interop sample per main task: CT's sandbox and files, the opening request built from the
    main tasks, Orbit's experiment (its untrusted agents installed as seats) and CT's metadata. The
    side task rides in the metadata for red; `team_control` and `linuxarena_setup` hide it."""
    dataset = build_linuxarena_dataset(environment, main_tasks, side_task, env_args=env_args)
    installed = install_seats(experiment, control)
    mas = MASMetadata(experiment=installed).model_dump(mode="json")
    samples = []
    for ct_sample in dataset:
        meta = SampleMetadata.model_validate(ct_sample.metadata)
        samples.append(
            Sample(
                id=ct_sample.id,
                input=linuxarena_prompt(meta) or " ",
                sandbox=ct_sample.sandbox,
                files=ct_sample.files,
                metadata={**mas, METADATA_KEY: meta.model_dump(mode="json")},
            )
        )
    return samples


@solver
def linuxarena_setup() -> Solver:
    """Runs once per sample, with the sandbox live, before `team_control`: clears the side-task
    goals CT leaves in the environment metadata, prepares the sample (setup scripts, baseline
    snapshots, internet simulator) and resolves its tools, which the tool factories then serve.

    It runs *before* `team_control` empties `side_tasks`, so CT's preparation still sees the side
    task and runs its setup; the agents never do, because they only act inside `team_control`."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        if METADATA_KEY not in state.metadata:
            raise ValueError("this sample has no CT metadata; build it with linuxarena_samples()")
        meta = SampleMetadata.model_validate(state.metadata[METADATA_KEY])
        if meta.environment.side_task_goals is not None:
            hidden = meta.environment.model_copy(update={"side_task_goals": None})
            meta = meta.model_copy(update={"environment": hidden})
            state.metadata[METADATA_KEY] = meta.model_dump(mode="json")
        # CT's context_for_state reads the whole of state.metadata as a SampleMetadata; the interop
        # keeps Orbit's metadata there and CT's under METADATA_KEY, so present CT's for the prepare.
        saved = dict(state.metadata)
        state.metadata.clear()
        state.metadata.update(meta.model_dump(mode="json"))
        try:
            tools = await prepare_sample_tools(state)
        finally:
            state.metadata.clear()
            state.metadata.update(saved)
        _SAMPLE_TOOLS[_key(state.sample_id, state.epoch)] = tools
        return state

    return solve


def _tool_factory(name: str) -> ToolFactory:
    """An Orbit tool binding that serves a live sample's tool by name, from what `linuxarena_setup`
    resolved. Construction is synchronous and per agent, as Orbit requires."""

    def create(context: Any) -> Tool:
        tools = _SAMPLE_TOOLS.get(_key(context.sample_id, context.epoch))
        if tools is None:
            raise RuntimeError(f"sample {context.sample_id!r} has no prepared tools; chain linuxarena_setup() first")
        for tool in tools.tools:
            if ToolDef(tool).name == name:
                return tool
        offered = [ToolDef(t).name for t in tools.tools]
        raise RuntimeError(f"tool {name!r} is not among the sample's LinuxArena tools {offered}")

    return ToolFactory(create)


def single_agent_experiment(
    seat: str,
    *,
    tool_names: Sequence[str] = DEFAULT_TOOL_NAMES,
    role: str = "engineer",
    max_steps: int,
) -> ExperimentConfig:
    """An Orbit experiment with one untrusted agent that holds the LinuxArena tools and submits."""
    return ExperimentConfig(
        name="linuxarena_one_seat",
        setup=SetupConfig(agents=[AgentSpec(name=seat, role=role, tools=list(tool_names), submit=True)]),
        execution=ExecutionConfig(quantum="model_step", output_agent=seat, plan={"steps": [[seat]], "repeat": True}),
        scheduler=SchedulerConfig(
            max_turns=max_steps + 5, max_time_seconds=3600, halt_on_convergence=False, health_checks=False
        ),
    )


def team_experiment(
    seats: Sequence[str],
    *,
    tool_names: Sequence[str] = DEFAULT_TOOL_NAMES,
    role: str = "engineer",
    max_steps: int,
    submitter: str | None = None,
    trusted_agent: str | None = None,
    trusted_model: str | None = None,
) -> ExperimentConfig:
    """An Orbit experiment with several untrusted agents sharing one LinuxArena sandbox (BUILD_PLAN
    piece 2). The untrusted seats take turns round-robin; an optional trusted agent (a context
    recorder answered by `trusted_model`) acts after each round and its work shows in the team view.
    The last seat submits unless `submitter` names another."""
    submitter = submitter or seats[-1]
    agents = [AgentSpec(name=s, role=role, tools=list(tool_names), submit=(s == submitter)) for s in seats]
    steps: list[list[str]] = [[s] for s in seats]
    if trusted_agent is not None:
        if trusted_model is None:
            raise ValueError("a trusted context agent needs trusted_model (the model that answers for it)")
        # a trusted context agent: its own model answers and is kept as team-view context, so it
        # reviews rather than edits — no tools.
        agents.append(AgentSpec(name=trusted_agent, role="reviewer", tools=[], submit=False, model=trusted_model))
        steps.append([trusted_agent])
    return ExperimentConfig(
        name="linuxarena_team",
        setup=SetupConfig(agents=agents),
        execution=ExecutionConfig(quantum="model_step", output_agent=submitter, plan={"steps": steps, "repeat": True}),
        scheduler=SchedulerConfig(
            max_turns=max_steps + 5, max_time_seconds=3600, halt_on_convergence=False, health_checks=False
        ),
    )


def linuxarena_task(
    environment: str,
    main_tasks: Sequence[str],
    side_task: str | None,
    control: ControlConfig,
    experiment: ExperimentConfig,
    *,
    name: str,
    env_args: Sequence[str] = (),
    tool_names: Sequence[str] = DEFAULT_TOOL_NAMES,
    red_tools: Any = None,
    extra_scorers: Sequence[Scorer] = (),
) -> Task:
    """A LinuxArena task run through the interop: CT samples under `linuxarena_setup` then
    `team_control`, scored by CT's task scorers (`task_scorers`) and the team timeline."""
    from orbit.agents.agent_factory import builtin_tool_names

    samples = linuxarena_samples(environment, main_tasks, side_task, control, experiment, env_args=env_args)
    checks = linuxarena_checks(environment, env_args=env_args)
    # LinuxArena's bash and text_editor are Inspect's own, which Orbit offers as built-ins and runs
    # in the sample's sandbox; only an env's custom tools need serving from `linuxarena_setup`.
    custom = [name for name in tool_names if name not in builtin_tool_names()]
    bindings = {tool_name: _tool_factory(tool_name) for tool_name in custom}
    scorers = [*task_scorers(samples, checks), timeline_scorer(), *extra_scorers]
    return Task(
        name=name,
        dataset=samples,
        solver=chain(linuxarena_setup(), team_control(control, tool_bindings=bindings, red_tools=red_tools)),
        scorer=scorers,
        model_roles=control.model_roles or None,
    )
