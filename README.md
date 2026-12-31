# eval-harness

Plug-in eval harness: an eval version of a software factory. The first host is [legal-eval](https://github.com/nehamungale/legal-eval). A second host, [toy-agent-eval](https://github.com/nehamungale/toy-agent-eval), plugs in through the same `lab.yaml` binding.

The harness does not rebuild the system under test. Inspect AI runs the samples; solvers call the host's own functions; scorers call the host's graders. Twin questions are generalised as **perturbation pairs**: change one input, then check that the answer flips or holds as the gold pair does.

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/nehamungale/eval-harness.git
cd eval-harness
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python3 -m pip install -e ".[dev]"

# See it work, with made-up data and no keys
python3 examples/support-pipeline/try_recorder.py
lab --config examples/support-pipeline/lab.yaml compare
./lab.sh                                             # the lab, at http://127.0.0.1:8766
```

Then `lab init ../your-product` drafts the connection to your own product. Keep the drafts, cases and logs in the product's repository, not this one.

`legal-eval` and `toy-agent-eval` are separate private repositories. Nothing above needs them: their tests are skipped, and the toy pack uses the bundled example. If you have access, clone them next to this folder and set `LEGAL_EVAL_PATH`.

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

# Local lab UI: upload questions, start and stop runs (127.0.0.1 only)
./lab.sh                  # http://127.0.0.1:8766
```

`lab compare` writes `.lab/<host>/selection.json` and `.lab/<host>/pinned.yaml`. `lab check` reads the pin, refreshes results (pass `--cache` to reuse the result cache), and fails if the metric is below the threshold, below the previous check, or below the pinned baseline.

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

The host has no grader. `packs.toy.target` calls those functions and grades `answer` against `expected`. A malformed model reply comes back as `answer: null` with an `error` and counts as wrong. Token counts come from the host's `usage`. Host resolution order is: `TOY_AGENT_PATH`, then `lab.yaml` `host.path`, then a sibling `../toy-agent-eval` checkout, then the bundled `examples/toy-agent` fixture. Falling back to the fixture prints a warning. The run summary records the resolved host path and whether the real host or the fixture was used.

## Failed calls and spending

**Retries.** Rate limits (429), timeouts, dropped connections and server errors are tried up to 5 times, waiting longer each time or as long as the provider asks (up to 2 minutes). Other errors, such as a bad key, stop at once. If a call still fails, the command exits with code 3. Finished cases are saved, so running the same `run` or `compare` again carries on from there (not with `--no-cache`; `check` starts over unless you pass `--cache`). A host that makes its own model calls handles its own retries.

**Spending limit.** Set a limit in `lab.yaml`, or `--max-dollars` for one command:

```yaml
budget:
  max_dollars: 10
  max_tokens: 5000000   # optional
```

It counts new model calls in that command, not cached results, and stops before the next case if a case as dear as the dearest so far would go over. A model's first case has no estimate, so it can go over by one case. A failed or malformed call that the provider billed but the harness never got a token count for is not included, so set a limit in the provider's console too. Dollars come from `price_in` and `price_out` (per million tokens) under `compare.candidates`; with a dollar limit set, a model without a price is refused.

## Check every pull request

1. Set `pin: pinned.yaml` in `lab.yaml`. `compare` then writes the chosen setup next to the config; commit it. `compare --offline` never overwrites it.
2. Copy `eval_lab/templates/eval-check.yml` to `.github/workflows/` in the product's repository and follow the notes at the top. `init` puts a copy with its drafts.

### Next to your unit tests

A test that gives the same result with no model involved belongs in the unit tests: sums, parsing, how the app handles a malformed reply. eval-harness is for whether the model answers well. If existing tests hold good inputs and right answers, load the same file in `load_cases`. `init` lists the tests that mention a model or prompt, and the workflow runs unit tests before any paid check.

### Must-pass cases

The score can hide a swap: one case breaks, another starts passing, and nothing moves. A must-pass case fails `check` on its own. Mark the product's own cases with `"must_pass": true`, or by id in `lab.yaml`:

```yaml
check:
  must_pass: ["refund-*"]
  repeats: 3   # run each case up to 3 times
  passes: 2    # right in 2 is right; the third run happens only on a split
```

With `repeats` set, one unlucky answer does not block a pull request. Most cases take two runs, so budget for about twice the cost. The default is one run.

### Save a real failure

Have the product log what it was given and what it answered, one JSON object per line (or use the [recorder](#watch-the-real-product), which writes this for you). `case` holds every field your `run_case` and `grade` read:

```json
{"id": "r-812", "case": {"input": "I bought it 31 days ago."}, "output": {"answer": "refund"}, "hide": ["Acme Ltd"]}
```

```
lab save-failure log.jsonl --id r-812
lab accept-case .lab/drafts/saved-1a2b3c4d.yaml
```

`save-failure` writes a draft and changes nothing else. It replaces emails, links, long numbers and the names listed under `hide`, which the product should fill in because it knows who the client is. `--replace "Acme Ltd=the buyer"` adds more. **It cannot find other names or addresses, so read the draft**. It suggests a twin by doubling the first quantity in the question, or leaves a copy for you to change. `accept-case` refuses until a person has filled in the right answers and confirmed both checks, then adds the case to `saved_cases.json` next to `lab.yaml`. Commit that file.

Saved cases run after the main ones and do not count towards the score, so adding one does not shift the baseline. `compare` warns if its pick gets one wrong.

The workflow runs `check` for every `evals/*/lab.yaml` and shows each score and cost on the run's summary page. `max_drop: 0` fails on any drop; with real models allow a little, for example `max_drop: 0.05`, because their answers vary.

## Watch the real product

`check` tests a change before it ships. The recorder shows how the product does with real users afterwards. It writes to a file on your own machine or server and sends nothing anywhere.

```python
from eval_lab.record import Recorder   # or copy that one file; it needs nothing installed

log = Recorder("logs/ai.jsonl")

with log.step("r-812", "triage", "openai:gpt-5.4-mini") as step:   # request id, feature, model
    reply = call_the_model()
    step.usage = {"in": 210, "out": 18}
    step.prompt = "v3"                 # a version name, optional

log.feedback("r-812", "rejected")      # or accepted, edited, redone
```

```bash
lab report logs/ai.jsonl            # the last 7 days against the 7 before; --days 1 for daily
```

The report gives steps, errors, time, cost and changed answers for each feature and model, says what got worse and which models or prompts were swapped, and lists the answers people changed. Costs use the prices in `lab.yaml`. Something counts as worse only with 20 steps in both periods, and when time or cost is up by a quarter, or errors or changed answers are up by at least 2 points and by more than chance usually gives. A changed answer counts against the last step of its request.

**Text is off by default.** The file holds no prompts, answers or error messages, but ids go in as you give them, so use ones that do not name a client. `Recorder(path, text=True)` also keeps `step.case`, `step.output` and `step.hide`, set on the last step, so that `save-failure` can turn a bad answer into a test. Get approval first if the text is a client's. Nothing deletes old files for you.

Try the whole loop with made-up requests and no keys: `python3 examples/support-pipeline/try_recorder.py`

## Selection rule

The rule lives in config before the run. Default: pick the cheapest model whose pair consistency is not clearly worse than the best, counting only pairs where one model is right and the other wrong. Each finalist's direct arm competes with its plan arms. At equal price and score, the one that used fewer tokens wins, then direct. Tied is a valid outcome.

Schedule:

1. Stage 0: scripted oracle and bait. If either scores wrong, `compare` stops before any paid model runs
2. Stage 1: every candidate, direct arm, adaptive repeats: two runs, more only if answers disagree, then a majority vote per item (a tie goes to the answer seen first)
3. Stage 2: finalists only, plan arms, framing screen first on `fixed_plan`

Every drop is logged with reason, paired evidence and tokens spent so far, counting every repeat. Token counts include results reused from the cache. Stage 0 thresholds live in `lab.yaml` under `compare.stage0` (`oracle_min`, `bait_max`).

## Pipelines: features that feed each other

When features run in a row, list them in `lab.yaml` and each can use its own model:

```yaml
pipeline:
  stages: [triage, policy, decide]   # in run order; the last one gives the final answer
  arm: direct                        # optional: the plan arm to run
```

`compare` then picks a model per stage, judged on the **end-to-end** score. It runs each model everywhere, then goes through the stages once, swapping in the other models one stage at a time. It keeps the cheapest mix that is not clearly worse than the best, runs it again to confirm, and pins it. This takes about stages × models runs, so it can miss a mix that only works when two stages change together.

`compare` also reports, per stage, how often it was right, how many wrong answers started there, and (if the pick is not perfect) what the end-to-end score would be if that stage were perfect. `check` gates on the end-to-end score and names the stages that dropped.

Try it with no keys: `python3 -m eval_lab --config examples/support-pipeline/lab.yaml compare`

What the connector needs:

- Call `agent.complete(system, user, case, stage)` with the stage name, so each call reaches that stage's model. A host that makes its own model calls can use `agent.spec_for(stage)`; it then reports no tokens per stage, and mixes are ranked by average list price.
- Return `stages: {name: output}` from `run_case`, and give cases `expected_steps: {name: {field: value}}`. For looser grading, define `grade_stage(case, stage, output)` returning true, false, or None for "not graded".
- Candidate prices are dollars per million tokens: `price_in` and `price_out`, or one `price` for both.

A mix is an ordinary agent spec, so it also works with `run --agent "pipeline:*=openai:gpt-5.5,triage=openai:gpt-5.4-mini"`. `packs/legal/pipeline.yaml` treats legal-eval's `fixed_plan` steps as stages.

## UI

`./lab.sh` opens at http://127.0.0.1:8766. It works straight after setup, with a made-up sample set and test agents that need no model or key.

| Page | What it's for |
|---|---|
| **Run** | Pick questions, a model and a workflow, and watch each question go through. Pause, stop after a question, and resume. Upload your own questions here. |
| **Runs** | Leaderboard and every run started from the page: replay, resume, or tick two to compare them question by question. |
| **Analysis** | Which step wrong answers start at, for each kind of question. |
| **Features** | The cheapest model that clears each feature's bar with 95% confidence and no more severe wrong answers than allowed. |
| **Checks**, **Compare**, **Pipeline**, **How it was picked** | Results of `lab check` and `lab compare`. |

**Models.** Ollama models on your computer are listed by themselves. For Claude, GPT or Gemini, put the key in `.env` and restart the lab. Runs pause at `budget.max_dollars` when `lab.yaml` sets one; each resume gets the full limit again.

**Your own questions.** Upload a CSV or JSON file with `feature`, `question` and `answer` (yes/no, one of the `options`, a number or a date), and optionally `context`, `twin` and `severity`. The page has a template. Sets not marked made-up or public are never sent to Gemini or Ollama's cloud, whose free tiers may keep prompts; Claude and GPT are allowed.

**Your product's questions** appear too when its `lab.yaml` is used: `python3 -m eval_lab --config path/to/lab.yaml serve`. An adapter can offer more with `question_sets()`, `WORKFLOWS` and `features()`; see `packs/legal/target.py`. legal-eval's own questions show only when its private checkout is present.

Uploads and full run logs, including questions and model answers, stay in `.lab/<project>/lab/`, which Git ignores. The server binds `127.0.0.1` only, rejects unexpected `Host` headers, and accepts changes only from its own page.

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
- `examples/support-pipeline/` three-stage pipeline that runs with no keys
