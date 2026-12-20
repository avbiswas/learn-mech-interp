"""Pack the results in ../out/*.json into report/data.js, which report/index.html reads.

    uv run python 05-transcoders/report/build.py      # re-run after any experiment, then open report/index.html

Only small summaries go in: 07_explore.json alone is ~29 MB, the page needs a few hundred KB.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")


def load(name):
    p = os.path.join(OUT, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


data = {}

data["tq"] = load("06_transcoder_quality")

tr = load("05_trace_circuit")
if tr:
    def graph(g, n_nodes=70, n_edges=260):
        nodes = g["nodes"]
        keep = set(i for i, n in enumerate(nodes) if n["kind"] != "feature")
        feats = sorted([i for i, n in enumerate(nodes) if n["kind"] == "feature"], key=lambda i: -nodes[i]["influence"])
        keep |= set(feats[:n_nodes])
        ids = sorted(keep)
        remap = {old: new for new, old in enumerate(ids)}
        slim = []
        for i in ids:
            n = dict(nodes[i])
            if "examples" in n: n["examples"] = [[round(v, 1), s] for v, s in n["examples"][:3]]
            if "says" in n: n["says"] = n["says"][:6]
            if "act" in n: n["act"] = round(n["act"], 1)
            n["influence"] = round(n["influence"], 4)
            slim.append(n)
        edges = [e for e in g["edges"] if e[0] in remap and e[1] in remap]
        edges = sorted(edges, key=lambda e: -abs(e[2]))[:n_edges]
        edges = [[remap[a], remap[b], round(w, 3)] for a, b, w in edges]
        return dict(text=g["text"], answer=g["answer"], tokens=g["tokens"], shares=g["shares"], nodes=slim, edges=edges)

    data["trace"] = {"yen": graph(tr["yen"]), "basketball": graph(tr["basketball"], 40, 150),
                     "interventions": tr["interventions"]}

ex = load("07_explore")
if ex:
    rows = []
    for cid, v in ex.items():
        r = dict(id=cid, a=v["a"], b=v.get("b"), top_a=v["top_a"][:3], top_b=(v.get("top_b") or [])[:3], kept=v["kept"])
        if "tests" in v:
            t = v["tests"]
            r.update(answer=v["answer"], versus=v["versus"], shares=v["shares"],
                     p=t["p_answer"], p_off=t["p_off"], p_swap=t["p_swap"], p_control=t["p_control"],
                     off=t["off"][:3], swap=t["swap"][:3], n_swapped=t["n_swapped"],
                     context=[dict(layer=c["layer"], feature=c["feature"], says=c["says"][:5],
                                   at=c["at"][:4], example=(c.get("examples") or [[0, ""]])[0])
                              for c in v["context"][:4]])
        rows.append(r)
    data["explore"] = rows

fu = load("08_followups")
if fu:
    fu["lang"].pop("top30", None)
    data["followups"] = fu

st = load("09_strengthen")
if st:
    data["strengthen"] = st

with open(os.path.join(HERE, "data.js"), "w") as f:
    f.write("window.DATA = ")
    json.dump(data, f, ensure_ascii=False, separators=(",", ":"), default=str)
    f.write(";\n")
print("wrote report/data.js:", round(os.path.getsize(os.path.join(HERE, "data.js")) / 1e3), "KB;",
      "sections:", [k for k, v in data.items() if v])
