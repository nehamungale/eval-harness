# Toy agent fixture

This folder is a stand-in host for `toy-agent-eval` while that repo is still being built.

Assumed interface (`toyagent.eval_api`):

- `load_cases() -> list[dict]`
- `run_case(case, *, agent, plan, settings) -> {output, usage, extra}`
- `grade(case, output, extra=None) -> {answer, expected, correct}`
- optional: `make_agent`, `load_plan`, `prompt_parts`

Point `TOY_AGENT_PATH` at the real repo once it implements the same protocol.
