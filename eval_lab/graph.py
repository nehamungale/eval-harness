"""Graph workflows as a solver: a DAG of nodes with deps, retries and contracts."""
from __future__ import annotations

from typing import Any, Callable


class GraphError(RuntimeError):
    pass


def topo_nodes(plan: dict) -> list[dict]:
    nodes = list(plan.get("nodes") or [])
    by_id = {n["id"]: n for n in nodes}
    seen: set[str] = set()
    order: list[dict] = []

    def visit(nid: str, stack: set[str]) -> None:
        if nid in seen:
            return
        if nid in stack:
            raise GraphError(f"cycle at {nid}")
        stack.add(nid)
        node = by_id[nid]
        for dep in node.get("deps") or []:
            if dep not in by_id:
                raise GraphError(f"{nid} depends on unknown node {dep}")
            visit(dep, stack)
        stack.remove(nid)
        seen.add(nid)
        order.append(node)

    for node in nodes:
        visit(node["id"], set())
    return order


def run_graph(
    plan: dict,
    run_node: Callable[[dict, dict[str, Any], int], dict],
    check_node: Callable[[dict, dict, dict[str, Any]], tuple[bool, str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a DAG. `run_node(node, prior_outputs, attempt)` returns the node output.

    Dependents of a failed node are skipped. Returns (outputs, extra).
    """
    states = {n["id"]: "pending" for n in plan.get("nodes") or []}
    outs: dict[str, Any] = {}
    halted = None
    events: list[dict] = []
    for node in topo_nodes(plan):
        nid = node["id"]
        deps = node.get("deps") or []
        if any(states[d] != "done" for d in deps):
            states[nid] = "skipped"
            events.append({"node": nid, "to": "skipped"})
            continue
        retries = int(node.get("retries") or 0)
        ok, msg, out = False, "", {}
        for attempt in range(1, retries + 2):
            states[nid] = "running"
            events.append({"node": nid, "to": "running", "attempt": attempt})
            out = run_node(node, outs, attempt)
            if check_node is None:
                ok, msg = True, ""
            else:
                ok, msg = check_node(node, out, outs)
            if ok:
                break
            if attempt <= retries:
                states[nid] = "retry"
                events.append({"node": nid, "to": "retry", "attempt": attempt, "msg": msg})
        if ok:
            outs[nid] = out
            states[nid] = "done"
        else:
            states[nid] = "failed"
            halted = halted or nid
        events.append({"node": nid, "to": states[nid], "msg": msg})
    extra = {"halted_at": halted, "states": states, "events": events}
    return outs, extra
