# eval-harness

Plug-in eval harness: an eval version of a software factory. The first host is [legal-eval](https://github.com/nehamungale/legal-eval). A second host, [toy-agent-eval](https://github.com/nehamungale/toy-agent-eval), plugs in through the same `lab.yaml` binding.

The harness does not rebuild the system under test. Inspect AI runs the samples; solvers call the host's own functions; scorers call the host's graders. Twin questions are generalised as **perturbation pairs**: change one input, then check that the answer flips or holds as the gold pair does.

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/nehamungale/eval-harness.git
cd eval-harness
python3 -m pip install -e ".[dev]"
git clone https://github.com/nehamungale/legal-eval.git ../legal-eval
export LEGAL_EVAL_PATH="$PWD/../legal-eval"
```

Copy `.env.example` to `.env` only when you have keys. Keys are read from the environment or `.env` and are never committed. This v1 is meant to run end to end with the scripted oracle and bait agents; live model calls are not required.

```bash
python3 -m pytest -q
```

## Commands

```bash
# Pipeline check on legal-eval (dev split, M01 only)
python3 -m eval_lab --config packs/legal/lab.yaml run --agent scripted:oracle --arm direct --items 'M01-*'
python3 -m eval_lab --config packs/legal/lab.yaml run --agent scripted:bait --arm fixed_plan --items 'M01-*'

# Compare scripted candidates, pick a winner by the rule in lab.yaml, pin it
python3 -m eval_lab --config packs/legal/lab.yaml compare --offline --items 'M01-*'

# CI gate: run only the pinned config; fail if pair consistency drops
python3 -m eval_lab --config packs/legal/lab.yaml check --items 'M01-*'

# Toy host (fixture until toy-agent-eval publishes the protocol)
export TOY_AGENT_PATH=/path/to/toy-agent-eval
python3 -m eval_lab --config packs/toy/lab.yaml compare --offline
python3 -m eval_lab --config packs/toy/lab.yaml check

# Draft a binding for a new host; review drafts before accepting
python3 -m eval_lab init ../legal-eval

# Local lab UI (127.0.0.1 only)
./lab.sh                  # http://127.0.0.1:8766
```

`lab compare` writes `.lab/<host>/selection.json` and `.lab/<host>/pinned.yaml`. `lab check` reads the pin.

Live candidates, when keys exist, are listed in `packs/legal/lab.yaml`: a top and a cheap model each from Claude, Gemini and GPT, plus an Ollama model. GPT uses a direct OpenAI adapter (`OPENAI_API_KEY`). Ranking runs omit the ungraded reasoning field. Results are cached by a hash of model, prompt, settings and plan.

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

`toy-agent-eval` was empty on `main` when this harness started. Its in-progress branch `cursor/toy-support-triage-agent-e8a1` later published:

- `toy_agent.load_cases()`
- `toy_agent.run_case(case, provider=...)`
- `toy_agent.describe()`
- cases with `pair`, `variant`, `relation` (`flip` or `preserve`), `edit`, `ticket`, `expected`, `bait`
- scripted providers `scripted:oracle` and `scripted:flawed` (`scripted:bait` is treated as flawed)

The host has no grader. `packs.toy.target` calls those functions and grades `answer` against `expected`. `packs/toy/lab.yaml` points at `TOY_AGENT_PATH` (default `/agent/repos/toy-agent-eval`). If that checkout is missing, the adapter falls back to `examples/toy-agent`, which implements the earlier assumed protocol (`load_cases`, `run_case(case, agent=, plan=, settings=)`, `grade`).

## Selection rule

The rule lives in config before the run. Default: pick the cheapest model whose pair consistency is not clearly worse than the best, counting only pairs where one model is right and the other wrong. Tied is a valid outcome.

Schedule:

1. Stage 0: scripted oracle and bait
2. Stage 1: every candidate, direct arm, adaptive repeats
3. Stage 2: finalists only, plan arms, framing screen first on `fixed_plan`

Every drop is logged with reason, paired evidence and tokens spent so far.

## UI

`./lab.sh` serves Observe (runs, scores, regressions), Compare, and How it was picked (funnel, head-to-head grid, scores by trap kind, spend vs running everything). The server binds `127.0.0.1` only.

## Security and reproducibility

- Never commit `.env` or API keys
- Local servers bind `127.0.0.1`
- Each run records seed, plan hash, config path, and versions of the harness, Inspect AI and Python

## Layout

- `eval_lab/` generic core
- `packs/legal/` legal-eval pack (perturbation edits, host adapter)
- `packs/toy/` toy binding
- `examples/toy-agent/` fixture host
