"""Tracing an idea through the model with transcoders (Qwen3-0.6B).

    "Fact: the currency used in the country whose capital is Tokyo is the"  ->  " yen"

The model never sees the word "Japan". If it gets "yen" by thinking Tokyo -> Japan -> yen, there should be a
"Japan" step in the middle. We look for it:

(a) Trace: swap the MLPs for transcoders, freeze attention, and walk back from " yen" (see tracing.py).
    Name the features that matter by the Wikipedia text that makes them fire hardest.
(b) Check it in the real model (attention no longer frozen):
    - switch the "Japan" features off: does "yen" go away?  Control: the same number of random features.
    - switch them off and switch on the "France" features from the same prompt about Paris: does it say "euro"?
    - do the same Japan features matter for other questions about Tokyo (language, country name)?
    "Japan" features = features in the circuit whose output, read through the unembedding, has Japan, Japanese or a
    Japanese city in its top 4 words. "France" features: the same rule for France, on the Paris prompt.

Run with all 28 transcoder layers downloaded (about 19 GB).
"""
import json, sys, torch
from tracing import load, trace, top_examples, says, corpus, run_with_edits, record, encode, available_layers, N_LAYERS
from common import save, r3

PROMPTS = {
    "yen": ("Fact: the currency used in the country whose capital is Tokyo is the", " yen"),
    "basketball": ("Fact: Michael Jordan plays the sport of", " basketball"),
}
assert len(available_layers()) == N_LAYERS, f"only {len(available_layers())} of {N_LAYERS} transcoder layers on disk"
model, tok = load()
tok.padding_side = "right"
texts = corpus(2000)
results = {}

for name, (text, answer) in PROMPTS.items():
    print(f"\n===== {text!r} -> {answer!r}")
    g, R, feats = trace(model, tok, text, answer=answer, log=lambda *a: None)
    shares = {k: sum(n["influence"] for n in g.nodes if n["kind"] == k) for k in ["token", "error", "feature"]}
    total = sum(shares.values())
    print("where the influence on the answer comes from:", {k: r3(v / total) for k, v in shares.items()})

    top = sorted([n for n in g.nodes if n["kind"] == "feature"], key=lambda n: -n["influence"])[:20]
    ex = top_examples(model, tok, [(n["layer"], n["feature"]) for n in top], texts)
    for n in top:
        n["examples"] = ex[(n["layer"], n["feature"])][:5]
        n["says"] = says(model, tok, n["layer"], n["feature"])
        print(f"\nL{n['layer']:2d} at {g.tokens[n['pos']]!r:10} #{n['feature']:<6} influence {n['influence']:.3f}  says {n['says']}")
        for v, s in n["examples"][:3]: print(f"      {v:5.1f}  {s}")
    results[name] = dict(text=text, answer=answer, tokens=g.tokens, shares={k: r3(v / total) for k, v in shares.items()},
                         nodes=g.nodes, edges=[e for e in g.edges if abs(e[2]) > 0.05])


# ---------- (b) interventions ----------
def concept_features(text, answer, words):
    """Features in the circuit whose top-4 output words contain one of `words`."""
    g, _, _ = trace(model, tok, text, answer=answer, log=lambda *a: None)
    return {(n["layer"], n["feature"]) for n in g.nodes if n["kind"] == "feature"
            and any(w.lower() in t.lower() for t in says(model, tok, n["layer"], n["feature"], k=4) for w in words)}


def firing(text, wanted):
    """Every (layer, word, feature, activation) where the wanted features fire on this prompt."""
    run, out = record(model, tok, text), []
    for l in sorted({l for l, _ in wanted}):
        f = encode(run, l)
        out += [(l, p, i, a) for p, i, a in zip(f.pos.tolist(), f.idx.tolist(), f.act.tolist()) if (l, i) in wanted]
    return out


TOKYO = PROMPTS["yen"][0]
JAPAN = concept_features(TOKYO, " yen", ["Japan", "Japanese", "Tokyo", "Osaka", "Kyoto"])
FRANCE = concept_features(TOKYO.replace("Tokyo", "Paris"), " euro", ["France", "French", "Paris", "Lyon", "Marseille"])
print("\nJapan features:", sorted(JAPAN), "\nFrance features:", sorted(FRANCE))
top = lambda text, edits=(): run_with_edits(model, tok, text, list(edits))[0][:4]
off = lambda text: [(l, p, i, -a) for l, p, i, a in firing(text, JAPAN)]
on = lambda text: firing(text.replace("Tokyo", "Paris"), FRANCE)      # the Paris prompt has the same length

checks = {}
for text in [TOKYO, "Fact: the language spoken in the country whose capital is Tokyo is",
             "Fact: the country whose capital is Tokyo is called"]:
    checks[text] = {"normal": top(text), "Japan off": top(text, off(text)), "Japan off, France on": top(text, off(text) + on(text))}
    print(f"\n{text!r}"); [print(f"   {k:22s} {v}") for k, v in checks[text].items()]

yen = tok.encode(" yen")[0]
p_yen = lambda edits=(): round(float(run_with_edits(model, tok, TOKYO, list(edits))[1][yen]), 4)
CURRENCY = concept_features(TOKYO, " yen", ["currency", "currencies", "money", "coin", "dollar"])
cur_off = [(l, p, i, -a) for l, p, i, a in firing(TOKYO, CURRENCY)]
probs = {"normal": p_yen(), "Japan off": p_yen(off(TOKYO)), "currency off": p_yen(cur_off), "both off": p_yen(off(TOKYO) + cur_off)}
print("\ncurrency features:", sorted(CURRENCY))
print("P(yen):", probs, "| currency off top:", top(TOKYO, cur_off))

run = record(model, tok, TOKYO); torch.manual_seed(0); n_off = len(off(TOKYO)); controls = []
for trial in range(5):                          # control: as many random active features, from the same layers
    edits = []
    for l in sorted({l for l, _ in JAPAN}):
        f = encode(run, l); pick = torch.randint(len(f.act), (n_off // len(JAPAN) + 1,))
        edits += [(l, int(f.pos[k]), int(f.idx[k]), -float(f.act[k])) for k in pick]
    controls.append(top(TOKYO, edits))
print("\nrandom features off (control):"); [print("  ", c) for c in controls]

results["interventions"] = dict(japan=sorted(JAPAN), france=sorted(FRANCE), currency=sorted(CURRENCY), p_yen=probs,
                                 checks=checks, random_controls=controls)
with open("out/05_trace_circuit.json", "w") as f:
    json.dump(results, f, indent=1)
