"""Follow-ups on the best graphs from 07_explore.py.

(a) full swaps on same-length pairs, like Japan -> France: switch off B's own context features and switch on A's,
    at the same positions. Does the cat start chasing what the dog chases?
(b) one concept, three languages: the "opposite of hot" graphs in English, Chinese and French. How many features
    do they share, and does switching off the shared ones break all three?
(c) "make Qwen think it's in a video game": add the video-game features from the "my character leveled up" graph
    into prompts that have nothing to do with games.

    uv run python 08_followups.py [swap] [lang] [game]
"""
import sys, json, torch
from tracing import load, trace, record, encode, run_with_edits, decoder_row, says, N_LAYERS
from common import r3

parts = sys.argv[1:] or ["swap", "lang", "game"]
model, tok = load()
out = {}


def firing(text):
    run, f_all = record(model, tok, text), {}
    for l in range(N_LAYERS):
        f = encode(run, l)
        for p, i, a in zip(f.pos.tolist(), f.idx.tolist(), f.act.tolist()):
            f_all.setdefault((l, i), []).append((p, a))
    return f_all


def context(text, answer, versus, other_firing, n):
    """The n most influential features in text's graph (answer vs versus) that never fire on the other prompt."""
    g, _, _ = trace(model, tok, text, answer=answer, versus=versus, log=lambda *x: None)
    feats = sorted([x for x in g.nodes if x["kind"] == "feature"], key=lambda x: -x["influence"])
    keys = []
    for x in feats:
        k = (x["layer"], x["feature"])
        if k not in other_firing and k not in keys: keys.append(k)
    return keys[:n]


def p_of(text, edits, word):
    top, probs = run_with_edits(model, tok, text, edits)
    return top[:4], r3(float(probs[tok.encode(word)[0]]))


# ---------------- (a) swaps
if "swap" in parts:
    PAIRS = [("The cat chased the", "The dog chased the"),
             ("Fact: the sound a dog makes is called a", "Fact: the sound a lion makes is called a"),
             ("Fact: Lionel Messi plays the sport of", "Fact: Michael Jordan plays the sport of"),
             ("Fact: Michael Jordan plays the sport of", "Fact: Lionel Messi plays the sport of"),
             ("Fact: the opposite of hot is", "Fact: the opposite of big is")]
    out["swap"] = []
    for a, b in PAIRS:
        assert len(tok(a).input_ids) == len(tok(b).input_ids)
        ans_a, ans_b = run_with_edits(model, tok, a, [])[0][0][0], run_with_edits(model, tok, b, [])[0][0][0]
        fa, fb = firing(a), firing(b)
        print(f"\n===== swap {a!r} ({ans_a!r}) into {b!r} ({ans_b!r})")
        row = dict(a=a, b=b, ans_a=ans_a, ans_b=ans_b, runs=[])
        for n in [4, 8, 16, 32]:
            ca, cb = context(a, ans_a, ans_b, fb, n), context(b, ans_b, ans_a, fa, n)
            edits = [(l, p, i, -v) for (l, i) in cb for p, v in fb[(l, i)]] + [(l, p, i, v) for (l, i) in ca for p, v in fa[(l, i)]]
            top, p = p_of(b, edits, ans_a)
            top_off, _ = p_of(b, [e for e in edits if e[3] < 0], ans_a)
            print(f"  n={n:2d}: B's own off -> {top_off[:3]} | + A's on -> P({ans_a!r}) = {p}  {top}")
            row["runs"].append(dict(n=n, p=p, top=top, only_off=top_off, a_feats=ca, b_feats=cb))
        out["swap"].append(row)

# ---------------- (b) one concept, three languages
if "lang" in parts:
    LANGS = {"en": ("Fact: the opposite of hot is", " cold"), "zh": ("中文：热的反义词是“", "冷"),
             "fr": ("En français, le contraire de « chaud » est «", " f")}
    graphs = {}
    for k, (text, ans) in LANGS.items():
        g, _, _ = trace(model, tok, text, answer=ans, log=lambda *x: None)
        tot = {}
        for x in g.nodes:
            if x["kind"] == "feature": tot[(x["layer"], x["feature"])] = tot.get((x["layer"], x["feature"]), 0) + x["influence"]
        graphs[k] = tot
        shares = {s: sum(x["influence"] for x in g.nodes if x["kind"] == s) for s in ["token", "error", "feature"]}
        print(f"\n{k}: {len(tot)} features in graph, influence {({s: r3(v / sum(shares.values())) for s, v in shares.items()})}")
    top30 = {k: set(sorted(v, key=lambda f: -v[f])[:30]) for k, v in graphs.items()}
    shared = top30["en"] & top30["zh"]
    print(f"\nshared by en and zh (top 30 each): {len(shared)}; also in fr: {len(shared & set(graphs['fr']))}")
    rows = []
    for l, i in sorted(shared, key=lambda f: -graphs["en"][f]):
        s = says(model, tok, l, i, 5)
        rows.append(dict(layer=l, feature=i, says=s, infl={k: r3(graphs[k].get((l, i), 0)) for k in graphs}))
        print(f"   L{l:2d} #{i:<6} says {s}  influence {rows[-1]['infl']}")
    res = {}
    for k, (text, ans) in LANGS.items():
        f = firing(text)
        off = [(l, p, i, -v) for (l, i) in shared if (l, i) in f for p, v in f[(l, i)]]
        base, p0 = p_of(text, [], ans)
        top, p1 = p_of(text, off, ans)
        run, ctrl = record(model, tok, text), []
        torch.manual_seed(0)
        for _ in range(3):
            e = []
            for l in sorted({l for l, _ in shared}):
                ff = encode(run, l); j = torch.randint(len(ff.act), (sum(1 for x in shared if x[0] == l),))
                e += [(l, int(ff.pos[m]), int(ff.idx[m]), -float(ff.act[m])) for m in j]
            ctrl.append(p_of(text, e, ans)[1])
        res[k] = dict(p=p0, p_off=p1, top_off=top, control=ctrl)
        print(f"  {k}: P({ans!r}) {p0} -> shared off {p1} {top[:3]} | random off {ctrl}")
    out["lang"] = dict(shared=rows, tests=res, top30={k: sorted(map(list, v)) for k, v in top30.items()})

# ---------------- (c) video-game features into ordinary prompts
if "game" in parts:
    SRC = "My character leveled up and learned a new"
    GAME = [(20, 106023), (23, 70252), (26, 153927), (25, 17012), (25, 82738)]   # gameplay/player, item, card game, tabletop RPG, video
    f = firing(SRC)
    peak = {k: max(v for _, v in f[k]) for k in GAME if k in f}
    print("\nvideo-game features and their peak activation in", repr(SRC))
    for (l, i), v in peak.items(): print(f"   L{l} #{i} peak {v:.1f} says {says(model, tok, l, i, 5)}")
    PROMPTS = ["I drank the potion to restore my", "After dinner, I sat on the couch and picked up the",
               "I opened the wooden chest and found a", "The best way to get stronger is to",
               "My little brother spent all weekend", "Yesterday I lost all my"]

    def steer_hooks(scale):
        hs = []
        for l in sorted({l for l, _ in peak}):
            v = sum(peak[(ll, i)] * decoder_row(ll, i) for ll, i in peak if ll == l) * scale
            def hook(m, a, o, v=v):
                o = o.clone()
                if o.shape[1] == 1: o[:, :] += v          # generating: the new word
                else: o[:, 1:] += v                       # the prompt (not the sink word)
                return o
            hs.append(model.model.layers[l].mlp.register_forward_hook(hook))
        return hs

    @torch.no_grad()
    def next_words(text, scale):
        hs = steer_hooks(scale) if scale else []
        try:
            p = model(tok(text, return_tensors="pt").input_ids).logits[0, -1].softmax(-1)
        finally:
            for h in hs: h.remove()
        v, i = p.topk(5)
        return [(tok.decode(t), r3(float(x))) for x, t in zip(v, i)]

    @torch.no_grad()
    def write(text, scale, seed):
        hs = steer_hooks(scale) if scale else []
        try:
            torch.manual_seed(seed)
            ids = tok(text, return_tensors="pt").input_ids
            g = model.generate(ids, max_new_tokens=30, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tok.eos_token_id)
        finally:
            for h in hs: h.remove()
        return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)

    rows = []
    for text in PROMPTS:
        print(f"\n--- {text!r}")
        row = dict(prompt=text, next={}, written={})
        for s in [0, 0.5, 1, 2]:
            row["next"][s] = next_words(text, s)
            print(f"  x{s}: {row['next'][s]}")
        for s in [0, 1]:
            row["written"][s] = [write(text, s, seed) for seed in range(2)]
            for w in row["written"][s]: print(f"  write x{s}: {w!r}")
        rows.append(row)
    out["game"] = dict(features=[dict(layer=l, feature=i, peak=r3(v)) for (l, i), v in peak.items()], prompts=rows)

old = {}
try: old = json.load(open("out/08_followups.json"))
except FileNotFoundError: pass
old.update(out)
with open("out/08_followups.json", "w") as fh:
    json.dump(old, fh, indent=1, default=str)
print("\nsaved out/08_followups.json")
