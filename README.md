# eval-harness

Plug-in eval harness: an eval version of a software factory. The first host is [legal-eval](https://github.com/nehamungale/legal-eval). A second host, [toy-agent-eval](https://github.com/nehamungale/toy-agent-eval), plugs in through the same `lab.yaml` binding.

The harness does not rebuild the system under test. Inspect AI runs the samples; solvers call the host's own functions; scorers call the host's graders. Twin questions are generalised as **perturbation pairs**: change one input, then check that the answer flips or holds as the gold pair does.

## Setup

Python 3.10 or newer.

These repositories are private. An anonymous `git clone` fails without GitHub credentials. Use the GitHub CLI or SSH:

```bash
gh repo clone nehamungale/eval-harness
cd eval-harness
python3 -m pip install -e ".[dev]"
gh repo clone nehamungale/legal-eval ../legal-eval
export LEGAL_EVAL_PATH="$PWD/../legal-eval"
```

SSH equivalent: `git clone git@github.com:nehamungale/eval-harness.git`.

Direct dependencies are pinned in `pyproject.toml` (`inspect-ai==0.3.298`, `pyyaml==6.0.1`). `constraints.txt` repeats those pins.

Copy `.env.example` to `.env` only when you have keys. Keys are read from the environment or `.env` and are never committed. This v1 is meant to run end to end with the scripted oracle and bait agents; live model calls are not required.

```bash
python3 -m pytest -q
```

Legal pack tests skip with a clear message when the private `legal-eval` checkout is missing. Toy tests use `toy-agent-eval` when it is available and otherwise the bundled fixture.

## Commands

```bash
# Pipeline check on legal-eval (dev split, M01 only)
python3 -m eval_lab --config packs/legal/lab.yaml run --agent scripted:oracle --arm direct --items 'M01-*'
python3 -m eval_lab --config packs/legal/lab.yaml run --agent scripted:bait --arm fixed_plan --items 'M01-*'

# Compare scripted candidates, pick a winner by the rule in lab.yaml, pin it
python3 -m eval_lab --config packs/legal/lab.yaml compare --offline --items 'M01-*'

# CI gate: run only the pinned config; fail if pair consistency drops
python3 -m eval_lab --config packs/legal/lab.yaml check --items 'M01-*'

# Toy host
gh repo clone nehamungale/toy-agent-eval ../toy-agent-eval
export TOY_AGENT_PATH="$PWD/../toy-agent-eval"
python3 -m eval_lab --config packs/toy/lab.yaml compare --offline
python3 -m eval_lab --config packs/toy/lab.yaml check

# Draft a binding for a new host; review drafts before accepting
python3 -m eval_lab init ../legal-eval

# Local lab UI (127.0.0.1 only)
./lab.sh                  # http://127.0.0.1:8766
```

`lab compare` writes `.lab/<host>/selection.json` and `.lab/<host>/pinned.yaml`. After the pick it confirms the winner on confirmation sets named in `lab.yaml` (`confirm.sets`). For legal-eval those are held-out M10 (`split: heldout`) and a fresh set (`qset: fresh-1`, files under `data/fresh/1/`). Point `LEGAL_EVAL_PATH` at a legal-eval checkout that contains those files. Selection never loads them. If a set is missing, confirmation records a skip and continues.

`lab check` reads the pin, refreshes results (pass `--cache` to reuse the result cache), and returns **PASS**, **FAIL**, or **INCONCLUSIVE**. The verdict compares the current score and its Wilson interval with the **pinned baseline** recorded at compare time, plus the absolute `threshold`. A drop whose interval still overlaps the baseline is INCONCLUSIVE. Previous-check scores are stored and shown in the UI so slow drift is visible, but they are not the gate: comparing only with the previous check would let a slow slide pass. Check also reruns the regression set and gates on per-trap-kind scores against the kinds recorded at pinning.

`lab regressions add <run_id>` stores failed items and pairs with their `failure_tag`. Check grows that set from new failures.

Live candidates, when keys exist, are listed in `packs/legal/lab.yaml`: a top and a cheap model each from Claude, Gemini and GPT, plus an Ollama model. GPT uses a direct OpenAI adapter (`OPENAI_API_KEY`). Ranking runs omit the ungraded reasoning field. Results are cached by a hash of model, prompt, settings, plan, full case record, dataset, host tree, grader source and harness version. Pass `--no-cache` to `run` or `compare` to recompute.

A relative `workdir` is resolved from the repository root so runs from any cwd share `.lab`. If the package is installed into `site-packages`, a relative workdir is resolved next to the config file instead.

## Binding a host

`lab.yaml` names the host path and a Python target.

Legal-eval uses a pack adapter (`packs.legal.target`) because its runner is plan-oriented: `load_cases`, `run_case`, `grade`, plus the host's scripted agents and `fixed_plan` DAG.

Any other host can implement this protocol:

```python
def load_cases() -> list[dict]: ...
def run_case(case, *, agent, plan, settings) -> dict: ...
def grade(case, output, extra=None) -> dict: ...
```

Each case needs `id`, `question` or `input`, `expected`, and for pairs `pair`, `variant`, `edit`. Optional: `make_agent`, `load_plan`, `prompt_parts`.

### Toy host binding

`toy-agent-eval` publishes:

- `toy_agent.load_cases()`
- `toy_agent.run_case(case, provider=...)`
- `toy_agent.describe()`
- cases with `pair`, `variant`, `relation` (`flip` or `preserve`), `edit`, `ticket`, `expected`, `bait`
- scripted providers `scripted:oracle` and `scripted:flawed` (`scripted:bait` is treated as flawed)

The host has no grader. `packs.toy.target` calls those functions and grades `answer` against `expected`. Host resolution order is: `TOY_AGENT_PATH`, then `lab.yaml` `host.path`, then a sibling `../toy-agent-eval` checkout, then the bundled `examples/toy-agent` fixture. Falling back to the fixture prints a warning. The run summary records the resolved host path and whether the real host or the fixture was used.

## Selection rule

The rule lives in config before the run. Default: pick the cheapest model whose pair consistency is not clearly worse than the best. "Clearly worse" is a paired exact test on discordant pairs, clustered by matter, logged in `selection.json` with the p-value. Tied is a valid outcome.

Adaptive repeats are fresh runs. Where a provider supports it, the harness sends a seed (base seed plus the repeat index) and records the served model and the temperature actually sent. Answers are combined by majority vote per item.

Pair summaries report Wilson intervals clustered by matter, both-correct and relation-consistent rates, and the share of hold pairs passed.

The framing screen drops a Stage 2 finalist below `framing_screen`. **`framing_screen: 0.0` disables the screen.** The toy host has no framing node, so its config leaves the screen off. The legal pack uses `0.5`.

Schedule:

1. Stage 0: scripted oracle and bait
2. Stage 1: every candidate, direct arm, adaptive repeats
3. Stage 2: finalists only, plan arms, framing screen first on `fixed_plan`

Every drop is logged with reason, paired evidence and tokens spent so far. Stage 0 thresholds live in `lab.yaml` under `compare.stage0` (`oracle_min`, `bait_max`).

## UI

`./lab.sh` serves Observe (runs, scores with intervals, check verdicts against the pinned baseline), Compare (pair consistency with intervals and cost), and How it was picked (funnel, paired-test head-to-head, scores by trap kind, confirmation sets, spend vs running everything). The server binds `127.0.0.1` only, rejects unexpected `Host` headers, and serves summary fields rather than per-item model outputs.

## Security and reproducibility

- Never commit `.env` or API keys
- Local servers bind `127.0.0.1`
- `lab.yaml` and host repositories are trusted code: the harness imports the configured adapter and puts the host on `sys.path`. Do not run a `lab.yaml` or host checkout you do not trust. Host paths are appended to `sys.path` so they cannot shadow the standard library.
- `${VAR}` expansion in `lab.yaml` is limited to host path variables such as `LEGAL_EVAL_PATH` and `TOY_AGENT_PATH`. Names ending in `_KEY`, `_TOKEN`, `_SECRET` or `_PASSWORD` are never expanded.
- Provider HTTP calls refuse redirects and do not copy upstream error bodies into exception text.
- Each run records seed, plan hash, config path and hash, dataset hash, resolved host, git commit and dirty state for the harness and host, and versions of the harness, Inspect AI and Python

## Layout

- `eval_lab/` generic core
- `packs/legal/` legal-eval pack (perturbation edits, host adapter)
- `packs/toy/` toy binding
- `examples/toy-agent/` fixture host
