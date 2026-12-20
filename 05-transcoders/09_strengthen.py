"""Controls and repeats for the best findings from 07 and 08.

(game) the video-game steering, now with a control: add random features of the same size at the same layers.
       Score = probability mass on game words (quest, boss, HP, loot, ...) for the next word, over many prompts.
(lang) is "one concept, many languages" a one-off? Repeat the hot/cold test for big/small, fast/slow, up/down,
       and check the shared features are specific: do the "cold" features also kill "small"?
(swap) more same-length concept swaps in the families that worked (people -> sport, animal -> sound/food).

    uv run python 09_strengthen.py [game] [lang] [swap]
"""
import sys, json, torch
from tracing import load, trace, record, encode, run_with_edits, decoder_row, says, N_LAYERS, N_FEATURES
from common import r3

parts = sys.argv[1:] or ["game", "lang", "swap"]
model, tok = load()
out = {}
quiet = lambda *x: None


def firing(text):
    run, f_all = record(model, tok, text), {}
    for l in range(N_LAYERS):
        f = encode(run, l)
        for p, i, a in zip(f.pos.tolist(), f.idx.tolist(), f.act.tolist()):
            f_all.setdefault((l, i), []).append((p, a))
    return f_all


def p_of(text, edits, word):
    top, probs = run_with_edits(model, tok, text, edits)
    return top[:4], r3(float(probs[tok.encode(word)[0]]))


def graph_features(text, ans, versus=None):
    g, _, _ = trace(model, tok, text, answer=ans, versus=versus, log=quiet)
    tot = {}
    for x in g.nodes:
        if x["kind"] == "feature": tot[(x["layer"], x["feature"])] = tot.get((x["layer"], x["feature"]), 0) + x["influence"]
    shares = {s: sum(x["influence"] for x in g.nodes if x["kind"] == s) for s in ["token", "error", "feature"]}
    return tot, r3(shares["error"] / sum(shares.values()))


def switch_off(text, keys):
    f = firing(text)
    return [(l, p, i, -v) for (l, i) in keys if (l, i) in f for p, v in f[(l, i)]]


# ---------------- (game) steering with a random control
if "game" in parts:
    SRC = "My character leveled up and learned a new"
    GAME = [(20, 106023), (23, 70252), (26, 153927), (25, 17012), (25, 82738)]
    f = firing(SRC)
    peak = {k: max(v for _, v in f[k]) for k in GAME if k in f}
    WORDS = [" quest", " boss", " level", " HP", " item", " items", " player", " game", " games", " skill", " skills",
             " ability", " abilities", " mana", " XP", " loot", " NPC", " inventory", " enemy", " enemies", " coins",
             " gold", " dungeon", " weapon", " weapons", " armor", " crafting", " stats", " stat", " scroll", " potion",
             " character", " characters", " monsters", " monster", " spell", " spells", " points", " health", " gems"]
    ids = sorted({tok.encode(w)[0] for w in WORDS})
    PROMPTS = ["I drank the potion to restore my", "After dinner, I sat on the couch and picked up the",
               "I opened the wooden chest and found a", "The best way to get stronger is to",
               "My little brother spent all weekend", "Yesterday I lost all my",
               "When I woke up this morning, the first thing I did was check my", "She saved up for months to buy a new",
               "The old man in the village told me to find the", "Before the big meeting, I need to upgrade my",
               "We walked into the dark cave and saw a", "My favourite part of the weekend is"]

    def vectors(kind, seed=0):
        """One vector per layer: the game features x their peak, or random features with the same norm."""
        vs = {}
        g = torch.Generator().manual_seed(seed)
        for l in sorted({l for l, _ in peak}):
            v = sum(peak[(ll, i)] * decoder_row(ll, i) for ll, i in peak if ll == l)
            if kind == "random":
                n = sum(1 for ll, _ in peak if ll == l)
                r = sum(decoder_row(l, int(i)) for i in torch.randint(N_FEATURES, (n,), generator=g))
                v = r * v.norm() / r.norm()
            vs[l] = v
        return vs

    def hooks(vs, scale):
        hs = []
        for l, v in vs.items():
            def hook(m, a, o, v=v * scale):
                o = o.clone()
                if o.shape[1] == 1: o[:, :] += v
                else: o[:, 1:] += v
                return o
            hs.append(model.model.layers[l].mlp.register_forward_hook(hook))
        return hs

    @torch.no_grad()
    def next_dist(text, vs, scale):
        hs = hooks(vs, scale) if vs else []
        try: p = model(tok(text, return_tensors="pt").input_ids).logits[0, -1].softmax(-1)
        finally:
            for h in hs: h.remove()
        return p

    @torch.no_grad()
    def write(text, vs, scale, seed):
        hs = hooks(vs, scale) if vs else []
        try:
            torch.manual_seed(seed)
            x = tok(text, return_tensors="pt").input_ids
            g = model.generate(x, max_new_tokens=40, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tok.eos_token_id)
        finally:
            for h in hs: h.remove()
        return tok.decode(g[0, x.shape[1]:], skip_special_tokens=True)

    game_v, rand_v = vectors("game"), [vectors("random", s) for s in range(3)]
    rows = []
    for text in PROMPTS:
        row = dict(prompt=text, mass={}, top={})
        for s in [1, 1.5, 2]:
            for name, vs in [("base", None), ("game", game_v)] + [(f"rand{k}", v) for k, v in enumerate(rand_v)]:
                if name == "base" and s != 1: continue
                p = next_dist(text, vs, s)
                key = name if name == "base" else f"{name}x{s}"
                row["mass"][key] = r3(float(p[ids].sum()))
                if name in ("base", "game") or name == "rand0":
                    v, i = p.topk(5); row["top"][key] = [(tok.decode(t), r3(float(q))) for q, t in zip(v, i)]
        rows.append(row)
        m = row["mass"]
        print(f"\n{text!r}\n  game-word mass: base {m['base']} | game x1 {m['gamex1']} x1.5 {m['gamex1.5']} x2 {m['gamex2']} "
              f"| random x2 {[m[f'rand{k}x2'] for k in range(3)]}")
        print(f"  top base {row['top']['base'][:4]}\n  top game x1.5 {row['top']['gamex1.5'][:4]}\n  top rand0 x2 {row['top']['rand0x2'][:4]}")
    avg = lambda key: r3(sum(r["mass"][key] for r in rows) / len(rows))
    summary = {k: avg(k) for k in rows[0]["mass"]}
    print("\nAVERAGE game-word mass:", summary)
    texts = []
    for text in ["Yesterday I lost all my", "When I woke up this morning, the first thing I did was check my",
                 "We walked into the dark cave and saw a", "My favourite part of the weekend is"]:
        for name, vs in [("base", None), ("game x1.5", game_v), ("random x1.5", rand_v[0])]:
            for seed in range(3):
                w = write(text, vs, 1.5, seed)
                texts.append(dict(prompt=text, kind=name, seed=seed, text=w))
                print(f"  [{name}] {text}{w!r}")
    out["game"] = dict(prompts=rows, average=summary, written=texts, words=WORDS)

# ---------------- (lang) one concept, many languages, for several concepts
if "lang" in parts:
    CONCEPTS = {
        "hot": {"en": ("Fact: the opposite of hot is", " cold"), "zh": ("中文：热的反义词是“", "冷")},
        "big": {"en": ("Fact: the opposite of big is", " small"), "zh": ("中文：大的反义词是“", "小")},
        "fast": {"en": ("Fact: the opposite of fast is", " slow"), "zh": ("中文：快的反义词是“", "慢")},
        "up": {"en": ("Fact: the opposite of up is", " down"), "zh": ("中文：上的反义词是“", "下")},
        "happy": {"en": ("Fact: the opposite of happy is", " sad"), "zh": ("中文：快乐的反义词是“", "悲")},
    }
    res, shared_by = {}, {}
    for c, langs in CONCEPTS.items():
        print(f"\n===== {c}")
        base = {k: p_of(t, [], a) for k, (t, a) in langs.items()}
        print("  base:", {k: (b[1], b[0][:2]) for k, b in base.items()})
        g = {k: graph_features(t, a) for k, (t, a) in langs.items()}
        top30 = {k: set(sorted(v[0], key=lambda f: -v[0][f])[:30]) for k, v in g.items()}
        shared = top30["en"] & top30["zh"]
        shared_by[c] = shared
        print(f"  shared top-30: {len(shared)}  error share {({k: v[1] for k, v in g.items()})}")
        for l, i in sorted(shared, key=lambda f: -g["en"][0][f])[:8]:
            print(f"     L{l:2d} #{i:<6} says {says(model, tok, l, i, 5)}")
        only = {k: sorted(top30[k] - shared, key=lambda f: -g[k][0][f])[:4] for k in langs}
        for k, fs in only.items():
            print(f"  only in {k}: " + "; ".join(f"L{l}#{i} {says(model, tok, l, i, 4)}" for l, i in fs))
        res[c] = dict(base={k: b[1] for k, b in base.items()}, n_shared=len(shared), shared=sorted(map(list, shared)),
                      error={k: v[1] for k, v in g.items()}, off={})
    print("\n===== specificity: switch off concept X's shared features, measure every concept's answer (en / zh)")
    for x in CONCEPTS:
        line = []
        for c, langs in CONCEPTS.items():
            ps = [p_of(t, switch_off(t, shared_by[x]), a)[1] for k, (t, a) in langs.items()]
            res[c]["off"][x] = ps
            line.append(f"{c} {ps}")
        print(f"  off {x:5s} -> " + " | ".join(line))
    print("  base       -> " + " | ".join(f"{c} {list(res[c]['base'].values())}" for c in CONCEPTS))
    out["lang"] = res

# ---------------- (swap) more concept swaps
if "swap" in parts:
    PAIRS = [("Fact: Serena Williams plays the sport of", "Fact: Tiger Woods plays the sport of"),
             ("Fact: Tiger Woods plays the sport of", "Fact: Serena Williams plays the sport of"),
             ("Fact: Tom Brady plays the sport of", "Fact: Lionel Messi plays the sport of"),
             ("Fact: the sound a cat makes is called a", "Fact: the sound a dog makes is called a"),
             ("Fact: the sound a cow makes is called a", "Fact: the sound a dog makes is called a"),
             ("Fact: a cow eats", "Fact: a cat eats"),
             ("The cat drank a bowl of", "The cow drank a bowl of"),
             ("People in the city of Rome mostly speak", "People in the city of Paris mostly speak"),
             ("People in the city of Tokyo mostly speak", "People in the city of Paris mostly speak"),
             ("In 1850, people traveled by", "In 2020, people traveled by"),
             ("Fact: the opposite of hot is", "Fact: the opposite of fast is")]
    out["swap"] = []
    for a, b in PAIRS:
        if len(tok(a).input_ids) != len(tok(b).input_ids):
            print(f"\nskip (length differs): {a!r} / {b!r}"); continue
        ans_a, ans_b = run_with_edits(model, tok, a, [])[0][0][0], run_with_edits(model, tok, b, [])[0][0][0]
        if ans_a == ans_b:
            print(f"\nskip (same answer {ans_a!r}): {a!r} / {b!r}"); continue
        fa, fb = firing(a), firing(b)
        ga, _ = graph_features(a, ans_a, ans_b)
        gb, _ = graph_features(b, ans_b, ans_a)
        ca_all = [k for k in sorted(ga, key=lambda f: -ga[f]) if k not in fb]
        cb_all = [k for k in sorted(gb, key=lambda f: -gb[f]) if k not in fa]
        print(f"\n===== swap {a!r} ({ans_a!r}) into {b!r} ({ans_b!r})")
        row = dict(a=a, b=b, ans_a=ans_a, ans_b=ans_b, runs=[])
        for n in [4, 8, 16, 32]:
            ca, cb = ca_all[:n], cb_all[:n]
            edits = [(l, p, i, -v) for (l, i) in cb for p, v in fb[(l, i)]] + [(l, p, i, v) for (l, i) in ca for p, v in fa[(l, i)]]
            top, p = p_of(b, edits, ans_a)
            print(f"  n={n:2d}: P({ans_a!r}) = {p}  {top}")
            row["runs"].append(dict(n=n, p=p, top=top, a_feats=ca, b_feats=cb))
        out["swap"].append(row)

old = {}
try: old = json.load(open("out/09_strengthen.json"))
except FileNotFoundError: pass
old.update(out)
with open("out/09_strengthen.json", "w") as fh:
    json.dump(old, fh, indent=1, default=str)
print("\nsaved out/09_strengthen.json")
