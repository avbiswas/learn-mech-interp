"""Turn the saved trace (out/05_trace_circuit.json, from 05_trace_circuit.py) into live/graph-data.js
for graph.html. Pure JSON work, no model: runs in a second and needs no GPU.

    uv run python live/build_graph.py
"""
import json, pathlib

HERE = pathlib.Path(__file__).parent
d = json.loads((HERE.parent / "out/05_trace_circuit.json").read_text())
g, iv = d["yen"], d["interventions"]
groups = {"japan": {tuple(x) for x in iv["japan"]}, "currency": {tuple(x) for x in iv["currency"]}}


def group(n):
    if n["kind"] == "feature":
        return next((k for k, s in groups.items() if (n["layer"], n["feature"]) in s), None)
    if n["kind"] == "token":
        return {"Tokyo": "japan", "currency": "currency"}.get(g["tokens"][n["pos"]].strip())
    return "answer" if n["kind"] == "logit" else None


nodes = []
for n in g["nodes"]:
    nodes.append(dict(kind=n["kind"], layer=n["layer"], pos=n["pos"], feature=n.get("feature"),
                      influence=round(n["influence"], 4), group=group(n),
                      says=n.get("says", [])[:5], examples=[e[1] for e in n.get("examples", [])[:3]]))

# The circuit's edges: both ends in a named group. Width is relative to the strongest edge into the same target,
# since edges into different nodes are on different scales.
named = {i for i, n in enumerate(nodes) if n["group"]}
edges = [e for e in g["edges"] if e[0] in named and e[1] in named and e[2] > 0]
top_in = {}
for s, t, w in edges:
    top_in[t] = max(top_in.get(t, 0), w)
edges = [(s, t, round(w / top_in[t], 3)) for s, t, w in edges if w / top_in[t] > 0.15]

checks = iv["checks"][g["text"]]
states = {   # what the model predicts next under each switch setting (all measured in 05_trace_circuit.py)
    "": checks["normal"],
    "japan": checks["Japan off"],
    "japan+france": checks["Japan off, France on"],
    "currency": [[" yen", iv["p_yen"]["currency off"]]],
    "currency+japan": [[" yen", iv["p_yen"]["both off"]]],
}
france = [dict(layer=l, feature=f) for l, f in iv["france"]]

data = dict(text=g["text"], tokens=g["tokens"], shares=g["shares"], nodes=nodes, edges=edges,
            france=france, states=states, controls=iv["random_controls"])
(HERE / "graph-data.js").write_text("const GRAPH = " + json.dumps(data) + ";\n")
print(f"{len(nodes)} nodes, {len(edges)} circuit edges -> live/graph-data.js")
