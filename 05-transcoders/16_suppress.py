"""What pushes an answer DOWN? A look at the graph's negative edges.

Tokyo prompt. The yen graph keeps features by |influence|, so features that push yen down are in it too; we only
ever drew the positive ones. Here:
(a) the strongest negative direct edges into " yen" and into " euro" (graph traced for each word on the Tokyo prompt)
(b) the France swap gave euro only 35%. Is something still holding euro down? Switch off the euro suppressors as well.
(c) switch off the yen suppressors on the normal prompt: does yen go up?
Controls: the same number of random active features.

    uv run python 16_suppress.py
"""
import json, torch
from tracing import load, trace, record, encode, run_with_edits, says, N_LAYERS
from common import r3

model, tok = load()
quiet = lambda *x: None
TOKYO = "Fact: the currency used in the country whose capital is Tokyo is the"
PARIS = TOKYO.replace("Tokyo", "Paris")
R5 = json.load(open("out/05_trace_circuit.json"))["interventions"]
JAPAN, FRANCE = {tuple(x) for x in R5["japan"]}, {tuple(x) for x in R5["france"]}


def firing(text):
    run, f_all = record(model, tok, text), {}
    for l in range(N_LAYERS):
        f = encode(run, l)
        for p, i, a in zip(f.pos.tolist(), f.idx.tolist(), f.act.tolist()):
            f_all.setdefault((l, i), []).append((p, a))
    return f_all


FT, FP = firing(TOKYO), firing(PARIS)
off = lambda keys, F=FT: [(l, p, i, -v) for (l, i) in keys if (l, i) in F for p, v in F[(l, i)]]
on = lambda keys, F=FP: [(l, p, i, v) for (l, i) in keys if (l, i) in F for p, v in F[(l, i)]]
SWAP = off(JAPAN) + on(FRANCE)
P = lambda edits, w: r3(float(run_with_edits(model, tok, TOKYO, edits)[1][tok.encode(w)[0]]))
TOP = lambda edits: run_with_edits(model, tok, TOKYO, edits)[0][:4]


def suppressors(word, n=12):
    g, _, _ = trace(model, tok, TOKYO, answer=word, log=quiet)
    li = len(g.nodes) - 1                                   # the logit node is last
    neg = sorted([(w, g.nodes[s]) for s, t, w in g.edges if t == li and w < 0 and g.nodes[s]["kind"] == "feature"], key=lambda x: x[0])
    pos = sorted([(w, g.nodes[s]) for s, t, w in g.edges if t == li and w > 0 and g.nodes[s]["kind"] == "feature"], key=lambda x: -x[0])
    tot_neg, tot_pos = -sum(w for w, _ in neg), sum(w for w, _ in pos)
    print(f"\n===== direct edges into {word!r}: positive total {tot_pos:.1f}, negative total {-tot_neg:.1f}")
    rows, seen = [], []
    for w, nd in neg:
        k = (nd["layer"], nd["feature"])
        if k in seen: continue
        seen.append(k)
        s = says(model, tok, *k, 6)
        rows.append(dict(layer=k[0], feature=k[1], word=g.tokens[nd["pos"]], weight=r3(w), says=s, japan=k in JAPAN))
        if len(rows) <= n: print(f"   {w:7.2f}  L{k[0]} #{k[1]} at {g.tokens[nd['pos']]!r}{' [JAPAN]' if k in JAPAN else ''}  says {s}")
    return rows, seen[:n], r3(tot_pos), r3(tot_neg)


def random_ctrl(n_feats, base_edits, word, exclude):
    torch.manual_seed(0); res = []
    keys = [k for k in FT if k not in exclude and k[0] >= 10]
    for _ in range(3):
        pick = [keys[j] for j in torch.randperm(len(keys))[:n_feats]]
        res.append(P(base_edits + off(pick), word))
    return res


out = {}
yen_rows, yen_sup, yp, yn = suppressors(" yen")
eur_rows, eur_sup, ep, en = suppressors(" euro")

print("\n===== (b) France swap + euro suppressors off")
eur_sup2 = [k for k in eur_sup if k not in JAPAN]            # Japan ones are already off in the swap
b = dict(swap=P(SWAP, " euro"), swap_top=TOP(SWAP),
         swap_plus=P(SWAP + off(eur_sup2), " euro"), swap_plus_top=TOP(SWAP + off(eur_sup2)),
         control=random_ctrl(len(eur_sup2), SWAP, " euro", JAPAN | set(eur_sup2)), n=len(eur_sup2))
print(f"   swap: P(euro) {b['swap']} {b['swap_top']}")
print(f"   swap + {b['n']} euro-suppressors off: P(euro) {b['swap_plus']} {b['swap_plus_top']}")
print(f"   swap + {b['n']} random features off: P(euro) {b['control']}")

print("\n===== (c) yen suppressors off on the normal prompt")
yen_sup2 = [k for k in yen_sup if k not in JAPAN]
c = dict(base=P([], " yen"), off=P(off(yen_sup2), " yen"), top=TOP(off(yen_sup2)),
         control=random_ctrl(len(yen_sup2), [], " yen", set(yen_sup2)))
print(f"   P(yen) {c['base']} -> {c['off']} {c['top']} | random {c['control']}")
# yen logit, which is easier to read than a probability near 1
lg = lambda edits: r3(float(run_with_edits(model, tok, TOKYO, edits)[1][tok.encode(' yen')[0]].log()))
print(f"   log P(yen): {lg([])} -> {lg(off(yen_sup2))}")

out = dict(yen=dict(suppressors=yen_rows[:20], pos_total=yp, neg_total=yn), euro=dict(suppressors=eur_rows[:20], pos_total=ep, neg_total=en),
           swap=b, yen_off=c)
json.dump(out, open("out/16_suppress.json", "w"), indent=1, default=str)
print("\nsaved out/16_suppress.json")
