"""Swap grids: put concept A's features into concept B's prompt, for every pair in a family.
A strong diagonal-off pattern = the model keeps "which animal" / "which city" in a few swappable features.

    uv run python 10_grid.py [animal] [city] [currency] [sport]
"""
import sys, json
from tracing import load, trace, record, encode, run_with_edits, N_LAYERS
from common import r3

parts = sys.argv[1:] or ["animal", "city"]
model, tok = load()
quiet = lambda *x: None
N = 16
FAM = {
    "animal": ("Fact: the sound a {} makes is called a", ["dog", "cat", "cow", "lion", "duck", "sheep", "horse", "pig", "frog", "owl"]),
    "currency": ("Fact: the currency used in the country whose capital is {} is the",
                 ["Tokyo", "Paris", "London", "Moscow", "Beijing", "Seoul", "Bangkok", "Cairo", "Washington", "Ottawa", "Canberra", "Stockholm", "Bern", "Delhi"]),
    "sport": ("Fact: {} plays the sport of", ["Michael Jordan", "Lionel Messi", "Tiger Woods", "Serena Williams", "Tom Brady",
              "Roger Federer", "LeBron James", "Babe Ruth", "Wayne Gretzky", "Usain Bolt", "Michael Phelps", "Mike Tyson"]),
    "city": ("People in the city of {} mostly speak", ["Rome", "Paris", "Berlin", "Madrid", "Tokyo", "Moscow", "Beijing", "Seoul", "Lisbon", "Cairo"]),
}


def firing(text):
    run, f_all = record(model, tok, text), {}
    for l in range(N_LAYERS):
        f = encode(run, l)
        for p, i, a in zip(f.pos.tolist(), f.idx.tolist(), f.act.tolist()):
            f_all.setdefault((l, i), []).append((p, a))
    return f_all


out = {}
for fam in parts:
    tmpl, items = FAM[fam]
    from collections import Counter
    L = Counter(len(tok(tmpl.format(x)).input_ids) for x in items).most_common(1)[0][0]
    items = [x for x in items if len(tok(tmpl.format(x)).input_ids) == L]
    info = {}
    for x in items:
        t = tmpl.format(x)
        top, probs = run_with_edits(model, tok, t, [])
        info[x] = dict(text=t, ans=top[0][0], p=top[0][1], fire=firing(t))
    # one answer per concept; drop concepts sharing an answer with an earlier one
    seen, keep = set(), []
    for x in items:
        if info[x]["ans"] not in seen: seen.add(info[x]["ans"]); keep.append(x)
    print(f"\n===== {fam}: " + ", ".join(f"{x}->{info[x]['ans']!r} {info[x]['p']}" for x in keep))
    # each concept's context features: graph for its answer, features silent on ALL other prompts in the family
    for x in keep:
        others = set().union(*[info[y]["fire"].keys() for y in keep if y != x])
        g, _, _ = trace(model, tok, info[x]["text"], answer=info[x]["ans"], log=quiet)
        tot = {}
        for n in g.nodes:
            if n["kind"] == "feature": tot[(n["layer"], n["feature"])] = tot.get((n["layer"], n["feature"]), 0) + n["influence"]
        info[x]["ctx"] = [k for k in sorted(tot, key=lambda k: -tot[k]) if k not in others][:N]
    grid = {}
    print(f"   rows = features put in, cols = prompt; cell = P(row's answer)")
    print("   " + " ".join(f"{y:>7}" for y in keep))
    for a in keep:
        cells = []
        for b in keep:
            fa, fb = info[a]["fire"], info[b]["fire"]
            if a == b: p = info[a]["p"]
            else:
                edits = [(l, p_, i, -v) for (l, i) in info[b]["ctx"] for p_, v in fb[(l, i)]] + \
                        [(l, p_, i, v) for (l, i) in info[a]["ctx"] for p_, v in fa[(l, i)]]
                top, probs = run_with_edits(model, tok, info[b]["text"], edits)
                p = r3(float(probs[tok.encode(info[a]["ans"])[0]]))
                grid[f"{a}->{b}"] = dict(p=p, top=top[:3])
            cells.append(p)
        print(f"{a:>7} " + " ".join(f"{c:7.2f}" for c in cells))
    # baseline: P(row's answer) on col's prompt with no edits
    base = {}
    for a in keep:
        for b in keep:
            if a != b:
                _, probs = run_with_edits(model, tok, info[b]["text"], [])
                base[f"{a}->{b}"] = r3(float(probs[tok.encode(info[a]["ans"])[0]]))
    ok = [k for k in grid if grid[k]["top"][0][0] == info[k.split('->')[0]]["ans"]]
    print(f"   swaps where the put-in answer becomes top-1: {len(ok)}/{len(grid)}; mean P {r3(sum(v['p'] for v in grid.values())/len(grid))} "
          f"vs no-edit mean {r3(sum(base.values())/len(base))}")
    out[fam] = dict(items=keep, answers={x: info[x]["ans"] for x in keep}, p={x: info[x]["p"] for x in keep},
                    ctx={x: info[x]["ctx"] for x in keep}, grid=grid, base=base)

old = {}
try: old = json.load(open("out/10_grid.json"))
except FileNotFoundError: pass
old.update(out)
json.dump(old, open("out/10_grid.json", "w"), indent=1, default=str)
print("\nsaved out/10_grid.json")
