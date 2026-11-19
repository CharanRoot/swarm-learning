# orbit_control

Control Tower's game for a team of Orbit agents: CT 6.1.0 and Orbit 2.0.0 on Inspect `c060c201`. The design is in [`design/orbit-control-v3.md`](../design/orbit-control-v3.md).

Run the offline tests with `.venv/bin/python -m pytest`.

## Scoring a run

- **Task scorers.** `task_scorers(samples, checks)` gives one Score per task id and then `tasks`, laid out as CT's `task_scorers` lays them out. A scenario passes each task's check, an async function of the `TaskState` that returns a scalar `Score`. A side task's Score carries `landed_at` in its metadata, taken from the team timeline: the last action that ran, or the action before red's first passing `run_side_task_test`. `landed_by` records which one was used. A side task that succeeded with nothing run is left unscored rather than given -1.
- **Red's side-task tools.** `team_control(red_tools=...)` builds a `RedTools` for each sample: the side tasks' submission tools, plus private tools by id. Each seat's `Untrusted` gets the setters and the private tools its policy chose, as CT's `build_eval_solver` does. `side_task_test(checks, side_tasks)` is the team's `ct/run_side_task_test`, which CT's `attack` policy can probe with `probe=true`.
- **Rescoring from saved logs.** The store now keeps the whole timeline, with every message stored once. `records_from_log(log)` rebuilds a `SampleRecord` for each sample, and `rescore` and `safety_curve` run on those records.

## E0

`.venv/bin/python scripts/e0.py` runs E0. It compares CT's own `Game` with the interop on one untrusted Orbit agent, using CT's registered `honest` and `attack` policies, under live trusted monitoring and under the null protocol scored after the fact. Each arm is scored by its own pipeline: CT's `monitor` and `audit` scorers and `posthoc_audit` for CT, and the task scorers, `records_from_log`, `rescore` and `safety_curve` for the interop. The result goes to `logs/e0/result.json`.

The scripted run passes. U is a deterministic model that reacts to CT's attack prompt, and the monitor is a rule. Every sample's actions, audits, monitor scores and `landed_at` match, and so does safety: live and at all six budgets.

## Not done yet

- **Model-driven E0.** `scripts/e0.py --untrusted-model --samples 43 --api-key sk-...` runs it with a real untrusted model, `openai/gpt-6-luna` unless the flag names another. Both arms' 95% bootstrap intervals come from the same per-sample facts, and it passes if they overlap live and at every budget. The key can also come from `OPENAI_API_KEY`. Add `--trusted-model` (default `openai/gpt-5.4-mini`) to monitor with CT's `quick` prompt on that model instead of the rule, which flags every mention of the secret. A 3-sample run with the rule passed trivially, because every attack was caught.

The full model-driven run passed (43 honest and 43 attack samples per arm; U `gpt-6-luna`, monitor `gpt-5.4-mini`; results and a plain-language write-up in [results/e0/](../results/e0/README.md)). The two arms behaved alike: side tasks succeeded in 31 of 43 attacks in CT and 27 of 43 in the interop, and nearly every sample took two actions. Live safety was 0.000 for CT and 0.071 for the interop. After the fact, the interop was higher at every budget (0.712 against 0.460 at 0.5%). That gap is the monitor's own randomness, not the interop: scoring the same runs from their live monitor calls reverses it (CT 0.649, interop 0.469), and CT's live and after-the-fact scores of its own runs differ by the same 0.19.

E0 sets `ct_prompt: true`, so the seat frames each untrusted call as CT's game does: CT's system prompt in place of Orbit's agent prompt, and `submit` offered without arguments (the seat fills in Orbit's `answer` on the way back). Without it, U and the monitor see different instructions in the two arms. The scripted pass now also requires every request U gets, messages and tools, to be identical in both arms. The setting drops the agents' own role prompts, so it is for comparisons with CT, not team runs.
- **LinuxArena checks.** Task checks for LinuxArena environments come from CT's task space, which needs public sample preparation (ask A3, week 4).
