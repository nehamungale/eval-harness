from eval_lab.graph import run_graph, topo_nodes


def test_topo_respects_deps():
    plan = {"nodes": [
        {"id": "apply", "deps": ["roles", "law"]},
        {"id": "frame", "deps": []},
        {"id": "roles", "deps": ["frame"]},
        {"id": "law", "deps": ["frame"]},
    ]}
    order = [n["id"] for n in topo_nodes(plan)]
    assert order.index("frame") < order.index("roles")
    assert order.index("law") < order.index("apply")


def test_failed_node_skips_dependents():
    plan = {"nodes": [
        {"id": "frame", "deps": [], "retries": 0},
        {"id": "law", "deps": ["frame"], "retries": 0},
    ]}

    def run_node(node, prior, attempt):
        return {"ok": node["id"] != "frame"}

    def check(node, out, prior):
        return (out.get("ok"), "bad frame")

    outs, extra = run_graph(plan, run_node, check)
    assert extra["states"]["frame"] == "failed"
    assert extra["states"]["law"] == "skipped"
    assert extra["halted_at"] == "frame"
