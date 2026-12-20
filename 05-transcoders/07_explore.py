"""Hunting for interesting attribution graphs in Qwen3-0.6B.

The idea that made the Tokyo -> yen example work: the answer depends on something the prompt never says
(Japan). The same trick, generalized: CONTRAST PAIRS. Two prompts end with the same words but set up a different
world before them, and the model answers differently:

    "My health bar was almost empty, so I quickly drank a"     -> potion   (a video game)
    "I was really thirsty after my run, so I quickly drank a"  -> water    (real life)

The features that make the difference ("I'm in a video game") are the hidden concept. For each pair:
  1. screen: does the model actually answer differently? (Qwen3-0.6B is small; many ideas fail here)
  2. trace A, with target logit(A's answer) - logit(B's answer): why potion and not water?
  3. context features: features in that graph that do NOT fire anywhere on prompt B
  4. tests on the real model:
     - off:  switch the context features off in A. Does A's answer go away?
     - swap: add them into B, on the shared ending words. Does B now give A's answer? ("make it think it's in a game")
     - control: switch off as many random active features in A
Singles (no contrast prompt) are only screened and traced, for multi-hop facts, rhymes, arithmetic and so on.

    uv run python 07_explore.py            # everything
    uv run python 07_explore.py game era   # only candidates whose id starts with these
"""
import sys, json, torch
from tracing import load, trace, record, encode, run_with_edits, says, top_examples, corpus, N_LAYERS
from common import r3

# (id, prompt A, prompt B or None). Pairs share their ending, so the "swap" has somewhere to put the features.
CANDIDATES = [
    # --- "Qwen thinks it's in a video game"
    ("game-potion",  "My health bar was almost empty, so I quickly drank a",
                     "I was really thirsty after my run, so I quickly drank a"),
    ("game-restore", "I drank the magic potion to restore my",
                     "I drank the herbal tea to restore my"),
    ("game-shield",  "The dragon breathed fire at my knight, so I raised my",
                     "The sun was shining in my eyes, so I raised my"),
    ("game-unlock",  "I beat the final boss and unlocked a new",
                     "I updated my phone and unlocked a new"),
    ("game-respawn", "In the video game, after you die you respawn at the last", None),
    ("game-npc",     "The old man in the village gave my character a new", None),
    # --- what era is it?
    ("era-travel",   "In 1850, most people traveled long distances by",
                     "In 2020, most people traveled long distances by"),
    ("era-light",    "In the Middle Ages, a house was lit at night by",
                     "In a modern city, a house is lit at night by"),
    ("era-message",  "In ancient Rome, to send a message far away you would use a",
                     "Today, to send a message far away you would use a"),
    # --- how does she feel?
    ("emotion-tears","She finally got the job she always wanted and cried tears of",
                     "Her old dog died yesterday and she cried tears of"),
    # --- what's the weather / where are we?
    ("weather-wear", "It was snowing heavily outside, so before leaving I put on my",
                     "It was a hot sunny day at the beach, so before leaving I put on my"),
    # --- which programming language?
    ("code-print",   "In Python, to show text on the screen you write",
                     "In JavaScript, to show text on the screen you write"),
    ("code-comment", "# Python\nx = 5  # set x\n# JavaScript\nlet y = 5;",
                     "# JavaScript\nlet y = 5;\n# Python\nx = 5  # set x\n# JavaScript\nlet y = 5;"),
    # --- hidden entity, like Tokyo -> Japan
    ("city-language","People in the city of Rome mostly speak",
                     "People in the city of Madrid mostly speak"),
    ("known-entity", "Michael Jordan is famous for playing",
                     "Michael Batkin is famous for playing"),
    ("hop-sushi",    "The currency of the country where sushi comes from is the", None),
    ("hop-boot",     "The language spoken in the country shaped like a boot is", None),
    ("hop-pyramids", "The capital of the country with the pyramids of Giza is", None),
    ("hop-snow",     "The opposite of the color of snow is", None),
    ("hop-moo",      "The animal that says moo gives us", None),
    ("hop-eiffel",   "The country where the Eiffel Tower stands uses the currency called the", None),
    # --- story worlds
    ("story-frog",   "The princess kissed the frog, and it turned into a", None),
    ("story-queen",  "The evil queen gave Snow White a poisoned", None),
    ("story-wizard", "The wizard pointed his magic", None),
    ("story-pirate", "Arr matey! The pirate captain buried his", None),
    ("story-space",  "The astronaut climbed out of the rocket and stepped onto the surface of the", None),
    # --- same idea, other languages (compare the graphs by hand)
    ("lang-en",      "The opposite of hot is", None),
    ("lang-fr",      "Le contraire de chaud est", None),
    ("lang-zh",      "热的反义词是", None),
    # --- planning and arithmetic (Anthropic's famous examples; may be too hard for 0.6B)
    ("rhyme-rabbit", "A rhyming couplet:\nHe saw a carrot and had to grab it,\nHis hunger was like a starving", None),
    ("math-add",     "36 + 59 =", None),
    ("math-small",   "12 + 7 =", None),
    # --- round 2 (sharper prompts, found by a quick screen)
    ("known-jordan", "Fact: Michael Jordan plays the sport of",
                     "Fact: Michael Batkin plays the sport of"),
    ("sport-messi",  "Fact: Lionel Messi plays the sport of",
                     "Fact: Michael Jordan plays the sport of"),
    ("space-ship",   "The astronaut looked out of the window of the",
                     "The sailor looked out of the window of the"),
    ("baby-milk",    "The baby was hungry, so his mother gave him a bottle of",
                     "The sailor was thirsty, so the captain gave him a bottle of"),
    ("game-skill",   "My character leveled up and learned a new",
                     "My son went to school and learned a new"),
    ("game-healer",  "In the RPG, the healer cast a spell to restore my", None),
    ("animal-chase", "The cat chased the",
                     "The dog chased the"),
    ("animal-sound", "Fact: the sound a dog makes is called a",
                     "Fact: the sound a lion makes is called a"),
    ("snow-built",   "In the snow, the kids built a",
                     "At the beach, the kids built a"),
    ("opp-hot",      "Fact: the opposite of hot is",
                     "Fact: the opposite of big is"),
    ("opp-zh",       "中文：热的反义词是“", None),
    ("opp-fr",       "En français, le contraire de « chaud » est «", None),
]

KEEP = 0.2            # A needs its answer at >= 20% (singles >= 40%); B only needs a different answer
N_CONTEXT = 12        # context features tested per pair

args = sys.argv[1:]
cands = [c for c in CANDIDATES if not args or any(c[0].startswith(a) for a in args)]
model, tok = load()
tok.padding_side = "right"


def top(text, edits=(), k=5):
    return run_with_edits(model, tok, text, list(edits), top=k)


def firing(text):
    """{(layer, feature): [(pos, act), ...]} for every active feature on this prompt."""
    run, out = record(model, tok, text), {}
    for l in range(N_LAYERS):
        f = encode(run, l)
        for p, i, a in zip(f.pos.tolist(), f.idx.tolist(), f.act.tolist()):
            out.setdefault((l, i), []).append((p, a))
    return out


def shared_ending(a, b):
    ia, ib = tok(a).input_ids, tok(b).input_ids
    n = 0
    while n < min(len(ia), len(ib)) and ia[-1 - n] == ib[-1 - n]: n += 1
    return n, len(ia), len(ib)


results, wanted = {}, set()
for cid, a, b in cands:
    r = results[cid] = dict(a=a, b=b)
    (ta, pa) = top(a); r["top_a"] = ta
    if b: r["top_b"] = top(b)[0]
    ans_a = ta[0][0]
    ans_b = r["top_b"][0][0] if b else None
    print(f"\n===== {cid}\n  A {a!r}\n    {ta}")
    if b: print(f"  B {b!r}\n    {r['top_b']}")
    ok = ta[0][1] >= (KEEP if b else 0.4) and (not b or ans_a.strip() != ans_b.strip())   # B may be unsure
    r["kept"] = ok
    if not ok:
        print("  -> skipped (model doesn't answer clearly / differently)"); continue

    g, _, _ = trace(model, tok, a, answer=ans_a, versus=ans_b, log=lambda *x: None)
    shares = {k: sum(n["influence"] for n in g.nodes if n["kind"] == k) for k in ["token", "error", "feature"]}
    tot = sum(shares.values())
    feats = sorted([n for n in g.nodes if n["kind"] == "feature"], key=lambda n: -n["influence"])
    r.update(tokens=g.tokens, answer=ans_a, versus=ans_b, shares={k: r3(v / tot) for k, v in shares.items()},
             graph=dict(nodes=g.nodes, edges=[e for e in g.edges if abs(e[2]) > 0.05]))
    for n in feats[:15]: n["says"] = says(model, tok, n["layer"], n["feature"], 6)
    r["top_features"] = feats[:15]
    print(f"  influence: {r['shares']}")
    for n in feats[:15]:
        print(f"   L{n['layer']:2d} at {g.tokens[n['pos']]!r:12} #{n['feature']:<6} infl {n['influence']:.3f}  says {n['says']}")
    wanted |= {(n["layer"], n["feature"]) for n in feats[:15]}
    if not b: continue

    # context features: in A's graph, never firing on B
    fb = firing(b)
    seen, ctx = set(), []
    for n in feats:
        key = (n["layer"], n["feature"])
        if key in fb or key in seen: continue
        seen.add(key); ctx.append(key)
        if len(ctx) == N_CONTEXT: break
    fa = firing(a)
    n_end, la, lb = shared_ending(a, b)
    off = [(l, p, i, -v) for (l, i) in ctx for p, v in fa[(l, i)]]
    swap = [(l, p - la + lb, i, v) for (l, i) in ctx for p, v in fa[(l, i)] if p >= la - n_end]   # on the shared ending
    yes = tok.encode(ans_a)[0]
    p_off = top(a, off); p_swap = top(b, swap)
    run_a, ctrl = record(model, tok, a), []
    torch.manual_seed(0)
    for trial in range(3):
        edits = []
        for l in sorted({l for l, _ in ctx}):
            f = encode(run_a, l); k = torch.randint(len(f.act), (sum(1 for x in ctx if x[0] == l),))
            edits += [(l, int(f.pos[j]), int(f.idx[j]), -float(f.act[j])) for j in k]
        ctrl.append(top(a, edits))
    r["context"] = [dict(layer=l, feature=i, at=[(g.tokens[p], round(v, 1)) for p, v in fa[(l, i)]],
                         says=says(model, tok, l, i, 6)) for l, i in ctx]
    r["tests"] = dict(p_answer=r3(float(pa[yes])), off=p_off[0], p_off=r3(float(p_off[1][yes])),
                      swap=p_swap[0], p_swap=r3(float(p_swap[1][yes])), n_swapped=len(swap),
                      control=[c[0][:3] for c in ctrl], p_control=[r3(float(c[1][yes])) for c in ctrl])
    wanted |= set(ctx)
    print(f"  context features (in A's graph, silent on B): {len(ctx)}")
    for c in r["context"]: print(f"   L{c['layer']:2d} #{c['feature']:<6} at {c['at'][:3]}  says {c['says']}")
    t = r["tests"]
    print(f"  P({ans_a!r}) in A: {t['p_answer']}  | context off: {t['p_off']} {t['off'][:3]}")
    print(f"  swapped into B ({t['n_swapped']} edits): P({ans_a!r}) = {t['p_swap']}  {t['swap'][:3]}")
    print(f"  control (random off): {t['p_control']}")

# where the features fire hardest in real text (one pass over the corpus for all of them)
if wanted:
    ex = top_examples(model, tok, sorted(wanted), corpus(2000))
    for r in results.values():
        for n in r.get("top_features", []) + r.get("context", []):
            n["examples"] = ex.get((n["layer"], n["feature"]), [])[:4]

import os
old = json.load(open("out/07_explore.json")) if os.path.exists("out/07_explore.json") else {}
old.update(results)                              # running a subset keeps the other candidates' results
with open("out/07_explore.json", "w") as f:
    json.dump(old, f, indent=1)
print("\nsaved out/07_explore.json")
