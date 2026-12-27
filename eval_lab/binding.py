"""Target binding: load a host repo and call its own functions.

The eval layer never rebuilds the system under test. A lab.yaml names either
a pack adapter or a host module that follows the generic protocol:

    load_cases() -> list[dict]
    run_case(case, *, agent, plan, settings) -> dict
    grade(case, output) -> dict
"""
from __future__ import annotations

import importlib
from typing import Any, Callable

from .config import LabConfig, ROOT
from .pipeline import PREFIX, PipelineAgent, stage_ids
from .safety import append_sys_path


def _import_from(module: str, attr: str | None = None) -> Any:
    mod = importlib.import_module(module)
    return getattr(mod, attr) if attr else mod


def attach_host(cfg: LabConfig) -> None:
    # Append rather than insert at 0 so a host file cannot shadow the stdlib
    # or an installed package (for example a host json.py).
    if cfg.host_path and cfg.host_sys_path:
        append_sys_path(cfg.host_path)
    append_sys_path(ROOT)


class Binding:
    def __init__(self, cfg: LabConfig):
        self.cfg = cfg
        attach_host(cfg)
        target = cfg.target
        adapter = target.get("adapter")
        if adapter:
            self.adapter = _import_from(adapter)
            bind = getattr(self.adapter, "bind_config", None)
            if callable(bind):
                bind(cfg)
        else:
            self.adapter = None
        self.protocol_module = target.get("module")
        self._load_cases = self._fn("load_cases")
        self._run_case = self._fn("run_case")
        self._grade = self._fn("grade")
        self._make_agent = self._fn("make_agent", required=False)
        self._load_plan = self._fn("load_plan", required=False)
        self.grade_stage = self._fn("grade_stage", required=False)
        self._prompt_parts = self._fn("prompt_parts", required=False)

    def _fn(self, name: str, required: bool = True) -> Callable | None:
        target = self.cfg.target
        spec = target.get(name)
        if spec:
            if ":" in spec:
                mod, attr = spec.split(":", 1)
                return _import_from(mod, attr)
            if self.adapter is not None:
                return getattr(self.adapter, spec)
            if self.protocol_module:
                return _import_from(self.protocol_module, spec)
        if self.adapter is not None and hasattr(self.adapter, name):
            return getattr(self.adapter, name)
        if self.protocol_module:
            mod = _import_from(self.protocol_module)
            if hasattr(mod, name):
                return getattr(mod, name)
        if required:
            raise AttributeError(f"binding {self.cfg.path} has no {name}")
        return None

    def load_cases(self, **kwargs) -> list[dict]:
        opts = dict(self.cfg.dataset or {})
        opts.update(kwargs)
        try:
            return list(self._load_cases(**opts) if opts else self._load_cases())
        except TypeError:
            return list(self._load_cases())

    def make_agent(self, spec: str) -> Any:
        if spec.startswith(PREFIX):
            return PipelineAgent(spec, self._make_one_agent, stage_ids(self.cfg.pipeline))
        return self._make_one_agent(spec)

    def _make_one_agent(self, spec: str) -> Any:
        if self._make_agent:
            return self._make_agent(spec)
        from .providers import make_provider
        return make_provider(spec)

    def load_plan(self, arm: str) -> dict:
        if self._load_plan:
            return self._load_plan(arm)
        plans = self.cfg.plans or {}
        if arm in plans:
            return plans[arm]
        return {"plan_id": arm, "nodes": [{"id": "answer", "deps": [], "action": "llm", "retries": 0}]}

    def prompt_parts(self, item: dict, include_reasoning: bool) -> dict:
        if self._prompt_parts:
            return self._prompt_parts(item, include_reasoning=include_reasoning)
        prefix = item.get("matter_prefix") or item.get("context") or ""
        question = item.get("question") or item.get("input") or ""
        fmt = 'Return {"answer": <answer>}.' if not include_reasoning else 'Return {"answer": <answer>, "reasoning": "<short>"}.'
        return {"system": item.get("system") or "Answer the question.", "prefix": prefix, "user": f"{question}\n\n{fmt}"}

    def run_case(self, case: dict, *, agent: Any, plan: dict, settings: dict) -> dict:
        return self._run_case(case, agent=agent, plan=plan, settings=settings)

    def grade(self, case: dict, output: dict, extra: dict | None = None) -> dict:
        try:
            return self._grade(case, output, extra or {})
        except TypeError:
            return self._grade(case, output)

    def host_info(self) -> dict:
        if self.adapter is not None and hasattr(self.adapter, "host_info"):
            return self.adapter.host_info()
        path = str(self.cfg.host_path) if self.cfg.host_path else None
        return {"path": path, "kind": "config" if path else "none"}
