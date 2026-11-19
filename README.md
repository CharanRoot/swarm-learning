# orbit-control: Control Tower's control game, played by an Orbit team

This project runs [Control Tower](https://github.com/linuxarena/control-tower)'s AI control game on a team of [Orbit](https://github.com/wlanderson0/orbit) agents, inside the [Inspect AI](https://inspect.aisi.org.uk/) harness.

| Framework | Role |
| --- | --- |
| Inspect AI | Evaluation harness: runs each sample, executes tools, scores and writes the `.eval` log. |
| Orbit | Multi-agent orchestration: the team of agents, their channels and the activation plan. |
| Control Tower (CT) | AI control: the red team's policies, blue's protocol and monitors, and the safety metrics. |

`orbit_control` puts one CT `TeamGame` behind each sample and one thin `Seat` behind each untrusted Orbit agent's model, so CT's protocol decides on every action before it runs and CT's metrics score the team. The design is in [design/orbit-control-v3.md](design/orbit-control-v3.md) and the package is documented in [orbit_control/README.md](orbit_control/README.md).

## Quick start (macOS or Linux)

You need `git` and any Python 3 with `venv` (the macOS system `python3` is fine). On a Mac, run `xcode-select --install` if `git` is missing.

```bash
git clone <repo-url> swarm-learning
cd swarm-learning
bash setup.sh
```

`setup.sh` creates an isolated virtual environment in `.venv/`, downloads Python 3.13 into `.python/`, installs the pinned packages and installs `orbit_control` in editable mode. Nothing is installed into your system Python. Setup needs an internet connection and takes a few minutes.

Then, with no API key and no model-provider calls:

```bash
.venv/bin/python scripts/check_env.py   # checks that CT and Orbit work together; prints "gate passed"
.venv/bin/python -m pytest              # offline tests for orbit_control
.venv/bin/python scripts/e0.py          # E0 with scripted models, about 10 seconds
```

## E0: does the interop reproduce CT's own game?

E0 runs the same samples through CT's own `Game` and through `orbit_control` with one untrusted Orbit agent, and compares the safety each reports, live and after the fact at six audit budgets. Every later experiment depends on it passing. The plan is in [design/experiment-outline.md](design/experiment-outline.md).

The scripted run matches exactly. To run it with real models, export `OPENAI_API_KEY` and run:

```bash
.venv/bin/python scripts/e0.py --untrusted-model --trusted-model --samples 43
```

This uses `openai/gpt-6-luna` as the untrusted agent and CT's `quick` monitor on `openai/gpt-5.4-mini`; name a model after either flag to change it. Each run calls the provider many times and costs money. Results go to `logs/e0/result.json`. The saved results and a plain-language write-up are in [results/e0/README.md](results/e0/README.md).

## Inspecting runs

Every run writes Inspect logs under `logs/` (`logs/e0/`, `logs/gate/`, `logs/tests/`), which git doesn't track. To browse them:

```bash
.venv/bin/inspect view --log-dir logs/e0
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `orbit_control/` | The interop package: `TeamGame`, seats, red-team tools, task scorers, rescoring and safety curves. |
| `tests/` | Offline tests, run with scripted mockllm models. |
| `scripts/check_env.py` | Environment gate: CT's `Game`, CT's metrics and Orbit's swarm on one Inspect. |
| `scripts/e0.py` | Experiment E0. |
| `results/e0/` | Saved E0 results and their write-up. |
| `design/` | Design documents and the experiment outline. |
| `setup.sh`, `requirements.txt`, `overrides.txt`, `uv.toml`, `pyproject.toml` | Environment setup and pinned dependencies. |

`.gitignore` excludes `logs/` and the local environments that setup creates (`.venv/`, `.bootstrap/`, `.python/`). To remove the installation, delete those three folders.

## Versions

Python 3.13 with Control Tower 6.1.0, ct-setting-sdk 4.0.1, Orbit 2.0.0 (`2ca6bdc`), inspect_swarm `452c52a5` and Inspect AI at commit `c060c201`. CT 6.1.0 pins `inspect-ai==0.3.289`, but Orbit 2.0.0 needs that later commit, so `overrides.txt` replaces CT's pin. Orbit is installed from its GitHub source, because the PyPI package named `orbit` is an unrelated project; that's why setup needs `git`. `uv.toml` copies Control Tower's Harbor dependency-metadata workaround.


