"""Stricter tests of the best results from 08-10.
(cur)  currency grid scored on the FULL currency name ("Canadian dollar", not just " Canadian"). A swap counts if,
       on B's prompt, A's full currency becomes more likely than B's own.
(game) the video-game strength between x1 and x1.5: game words per sample vs how repetitive the text gets.
(fr)   the en/zh shared features for fast/slow and big/small, switched off in French.

    uv run python 13_round3.py [cur] [game] [fr]
"""
import sys, json, math, torch
from tracing import load, record, encode, run_with_edits, decoder_row, N_LAYERS, N_FEATURES
from common import r3

parts = sys.argv[1:] or ["cur", "game", "fr"]
model, tok = load()
out = {}


def firing(text):
    run, f_all = record(model, tok, text), {}
    for l in range(N_LAYERS):
        f = encode(run, l)
        for p, i, a in zip(f.pos.tolist(), f.idx.tolist(), f.act.tolist()):
            f_all.setdefault((l, i), []).append((p, a))
    return f_all


def p_seq(text, edits, cont):
    """P(cont | text) with the edits (which sit on prompt positions only)."""
    ids, lp = tok.encode(cont), 0.0
    for k, t in enumerate(ids):
        _, probs = run_with_edits(model, tok, text + tok.decode(ids[:k]), edits)
        lp += math.log(float(probs[t]) + 1e-12)
    return math.exp(lp)


if "cur" in parts:
    G = json.load(open("out/10_grid.json"))["currency"]
    tmpl = "Fact: the currency used in the country whose capital is {} is the"
    FULL = {"Tokyo": " yen", "Paris": " euro", "London": " pound", "Moscow": " ruble", "Beijing": " yuan", "Seoul": " won",
            "Bangkok": " Thai baht", "Cairo": " Egyptian pound", "Washington": " US dollar", "Ottawa": " Canadian dollar",
            "Canberra": " Australian dollar", "Stockholm": " Swedish krona", "Delhi": " rupee"}
    it = [x for x in G["items"] if x in FULL]
    F = {x: firing(tmpl.format(x)) for x in it}
    ctx = {x: [tuple(k) for k in G["ctx"][x]] for x in it}
    base = {x: r3(p_seq(tmpl.format(x), [], FULL[x])) for x in it}
    print("full-name P on own prompt:", base)
    grid, wins = {}, 0
    for a in it:
        row = []
        for b in it:
            if a == b: row.append(base[a]); continue
            e = [(l, p, i, -v) for (l, i) in ctx[b] for p, v in F[b][(l, i)]] + [(l, p, i, v) for (l, i) in ctx[a] for p, v in F[a][(l, i)]]
            pa, pb = p_seq(tmpl.format(b), e, FULL[a]), p_seq(tmpl.format(b), e, FULL[b])
            grid[f"{a}->{b}"] = dict(pa=r3(pa), pb=r3(pb)); wins += pa > pb; row.append(r3(pa))
        print(f"{a:>10} " + " ".join(f"{c:5.2f}" for c in row))
    n = len(it) * (len(it) - 1)
    print(f"swaps where A's full currency beats B's own: {wins}/{n}")
    out["cur"] = dict(items=it, full=FULL, base=base, grid=grid, wins=wins, n=n)

if "game" in parts:
    SRC = "My character leveled up and learned a new"
    GAME = [(20, 106023), (23, 70252), (26, 153927), (25, 17012), (25, 82738)]
    f = firing(SRC)
    peak = {k: max(v for _, v in f[k]) for k in GAME if k in f}
    vec = {l: sum(peak[(ll, i)] * decoder_row(ll, i) for ll, i in peak if ll == l) for l in sorted({l for l, _ in peak})}
    WORDS = ["quest", "boss", "level", "HP", "item", "player", "game", "skill", "abilit", "mana", "XP", "loot", "NPC",
             "inventory", "enem", "coin", "gold", "dungeon", "weapon", "armor", "craft", "stat", "scroll", "potion",
             "monster", "spell", "health", "gem", "drop", "upgrade", "character", "points"]
    PROMPTS = ["When I woke up this morning, the first thing I did was check my", "Yesterday I lost all my",
               "We walked into the dark cave and saw a", "My favourite part of the weekend is",
               "I opened the wooden chest and found a", "Before the big meeting, I need to upgrade my"]

    @torch.no_grad()
    def write(text, scale, seed):
        hs = []
        for l, v in vec.items():
            def hook(m, a, o, v=v * scale):
                o = o.clone()
                if o.shape[1] == 1: o[:, :] += v
                else: o[:, 1:] += v
                return o
            if scale: hs.append(model.model.layers[l].mlp.register_forward_hook(hook))
        try:
            torch.manual_seed(seed)
            x = tok(text, return_tensors="pt").input_ids
            g = model.generate(x, max_new_tokens=40, do_sample=True, temperature=0.7, top_p=0.9,
                               repetition_penalty=1.3, pad_token_id=tok.eos_token_id)
        finally:
            for h in hs: h.remove()
        return tok.decode(g[0, x.shape[1]:], skip_special_tokens=True)

    rows = []
    for s in [0, 1.0, 1.15, 1.3, 1.5]:
        texts = [(p, seed, write(p, s, seed)) for p in PROMPTS for seed in range(5)]
        gamey = [sum(w.lower() in t.lower() for w in [x.lower() for x in WORDS]) for _, _, t in texts]
        words = [t.split() for _, _, t in texts]
        distinct = [len(set(w)) / max(1, len(w)) for w in words]
        r = dict(scale=s, game_words=r3(sum(gamey) / len(texts)), any_game=r3(sum(g > 0 for g in gamey) / len(texts)),
                 distinct=r3(sum(distinct) / len(texts)), texts=texts)
        rows.append(r)
        print(f"\nx{s}: game words per sample {r['game_words']}, samples with any {r['any_game']}, distinct-word ratio {r['distinct']}")
        for (p, seed, t), g in list(zip(texts, gamey))[::5]: print(f"   [{g}] {p}{t!r}")
    out["game"] = rows

if "fr" in parts:
    R = json.load(open("out/09_strengthen.json"))["lang"]
    FR = {"hot": "En français, le contraire de « chaud » est «", "fast": "En français, le contraire de « rapide » est «",
          "big": "En français, le contraire de « grand » est «"}
    res = {}
    for c, text in FR.items():
        f = firing(text)
        top, probs = run_with_edits(model, tok, text, [])
        ans = top[0][0]
        row = {}
        for x in FR:
            sh = [tuple(k) for k in R[x]["shared"]]
            e = [(l, p, i, -v) for (l, i) in sh if (l, i) in f for p, v in f[(l, i)]]
            t2, pr = run_with_edits(model, tok, text, e)
            row[x] = dict(p=r3(float(pr[tok.encode(ans)[0]])), top=t2[:3])
        res[c] = dict(ans=ans, base=top[:3], off=row)
        print(f"\nfr {c}: base {top[:3]}  " + " | ".join(f"{x}-features off: P({ans!r})={row[x]['p']}" for x in FR))
    out["fr"] = res

old = {}
try: old = json.load(open("out/13_round3.json"))
except FileNotFoundError: pass
old.update(out)
json.dump(old, open("out/13_round3.json", "w"), indent=1, default=str)
print("\nsaved out/13_round3.json")
