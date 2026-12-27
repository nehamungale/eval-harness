"""What model calls cost, and a limit that stops a run before it goes over."""
from __future__ import annotations

from .pipeline import ANY, PREFIX, parse_spec
from .select import DEFAULT_CANDIDATES

FREE = ("scripted:", "ollama:")


class BudgetExceeded(RuntimeError):
    pass


class Prices:
    """Dollars per million tokens, from the candidates in lab.yaml.

    A candidate gives price_in and price_out, or one price used for both.
    Scripted and Ollama models are free unless a price is given.
    """

    def __init__(self, candidates: list[dict]):
        self._rates: dict[str, tuple[float, float]] = {}
        for c in candidates:
            flat = c.get("price")
            rate_in, rate_out = c.get("price_in", flat), c.get("price_out", flat)
            if rate_in is not None and rate_out is not None:
                self._rates[c["id"]] = (float(rate_in), float(rate_out))

    def rates(self, model: str) -> tuple[float, float] | None:
        if model in self._rates:
            return self._rates[model]
        return (0.0, 0.0) if model.startswith(FREE) else None

    def blended(self, model: str) -> float:
        """One number for ranking when token counts are missing: three input tokens to one output."""
        rate_in, rate_out = self.rates(model) or (0.0, 0.0)
        return (3 * rate_in + rate_out) / 4

    def cost(self, model: str, usage: dict) -> float:
        rate_in, rate_out = self.rates(model) or (0.0, 0.0)
        return (int(usage.get("in") or 0) * rate_in + int(usage.get("out") or 0) * rate_out) / 1e6

    def spec_cost(self, spec: str, usage: dict, stage_usage: dict | None = None) -> float:
        """Cost of an agent spec. A pipeline without tokens per stage is priced at its dearest model."""
        if not spec.startswith(PREFIX):
            return self.cost(spec, usage)
        models = parse_spec(spec)
        if stage_usage:
            return sum(self.cost(models.get(s) or models[ANY], used) for s, used in stage_usage.items())
        return max(self.cost(model, usage) for model in models.values())

    def unpriced(self, spec: str) -> list[str]:
        models = parse_spec(spec).values() if spec.startswith(PREFIX) else [spec]
        return sorted({m for m in models if self.rates(m) is None})


class Budget:
    """Counts new spending in one command. Results reused from the cache cost nothing.

    The next case is refused if the dearest case so far for that agent would go
    over. An agent's first case has no estimate, so it can go over by that one case.
    """

    def __init__(self, prices: Prices, max_dollars: float | None = None, max_tokens: int | None = None):
        for name, value in (("max_dollars", max_dollars), ("max_tokens", max_tokens)):
            if value is not None and float(value) <= 0:
                raise ValueError(f"budget.{name} must be more than 0")
        self.prices = prices
        self.max_dollars = None if max_dollars is None else float(max_dollars)
        self.max_tokens = None if max_tokens is None else int(max_tokens)
        self.dollars = 0.0
        self.tokens = 0
        self.cases = 0
        self._largest: dict[str, tuple[float, int]] = {}

    def check_priced(self, spec: str) -> None:
        if missing := self.prices.unpriced(spec):
            raise ValueError(
                f"a dollar limit is set but there is no price for {', '.join(missing)}. "
                "Add price_in and price_out under compare.candidates in lab.yaml."
            )

    def before(self, spec: str) -> None:
        if self.max_dollars is not None:
            self.check_priced(spec)
        next_dollars, next_tokens = self._largest.get(spec, (0.0, 0))
        over_dollars = self.max_dollars is not None and (
            self.dollars >= self.max_dollars or self.dollars + next_dollars > self.max_dollars)
        over_tokens = self.max_tokens is not None and (
            self.tokens >= self.max_tokens or self.tokens + next_tokens > self.max_tokens)
        if over_dollars or over_tokens:
            limit = f"${self.max_dollars:.2f}" if over_dollars else f"{self.max_tokens:,} tokens"
            raise BudgetExceeded(
                f"stopped at the spending limit of {limit}: {self.cases} new cases used "
                f"${self.dollars:.2f} and {self.tokens:,} tokens")

    def after(self, spec: str, row: dict) -> None:
        usage = row.get("usage") or {}
        tokens = int(usage.get("in") or 0) + int(usage.get("out") or 0)
        dollars = self.prices.spec_cost(spec, usage, row.get("stage_usage"))
        self.cases += 1
        self.tokens += tokens
        self.dollars += dollars
        most_dollars, most_tokens = self._largest.get(spec, (0.0, 0))
        self._largest[spec] = (max(most_dollars, dollars), max(most_tokens, tokens))

    def summary(self) -> dict:
        return {"dollars": round(self.dollars, 4), "tokens": self.tokens, "new_cases": self.cases,
                "max_dollars": self.max_dollars, "max_tokens": self.max_tokens}


def make_budget(cfg, max_dollars: float | None = None, candidates: list[dict] | None = None) -> Budget:
    """The budget from lab.yaml. A limit given on the command line replaces max_dollars."""
    limits = cfg.data.get("budget") or {}
    if candidates is None:
        candidates = [*(cfg.compare.get("offline_candidates") or []), *(cfg.compare.get("candidates") or DEFAULT_CANDIDATES)]
    return Budget(Prices(candidates), max_dollars if max_dollars is not None else limits.get("max_dollars"),
                  limits.get("max_tokens"))
