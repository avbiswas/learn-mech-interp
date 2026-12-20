"""Does the video-game trick work for other themes? For each theme: a themed prompt and a plain prompt with the
same ending. The theme features = the top-5 graph features of the themed prompt that are silent on the plain one.
Add them (x peak) into everyday prompts and sample (repetition_penalty 1.3).

    uv run python 14_themes.py
"""
import json, torch
from tracing import load, trace, record, encode, decoder_row, says, N_LAYERS
from common import r3

model, tok = load()
quiet = lambda *x: None
THEMES = {
    "video game": ("My character leveled up and learned a new", "My daughter grew up and learned a new", " skill"),
    "pirate": ("The pirate captain raised the black flag and ordered the crew to load the", "The office manager raised the budget and ordered the team to load the", None),
    "space": ("The astronauts aboard the space station looked out the window at the", "The students aboard the school bus looked out the window at the", None),
    "medieval": ("The knight bowed before the king and drew his", "The waiter bowed before the guest and drew his", None),
    "horror": ("The ghost in the haunted house slowly opened the", "The cat in the quiet house slowly opened the", None),
    "cooking": ("The chef seasoned the pan, added garlic, and stirred the", "The kid painted the fence, added stickers, and stirred the", None),
}
PROMPTS = ["When I woke up this morning, the first thing I did was check my", "Yesterday I lost all my",
           "My favourite part of the weekend is", "Before the big meeting, I need to"]


def firing(text):
    run, f_all = record(model, tok, text), {}
    for l in range(N_LAYERS):
        f = encode(run, l)
        for p, i, a in zip(f.pos.tolist(), f.idx.tolist(), f.act.tolist()):
            f_all.setdefault((l, i), []).append((p, a))
    return f_all


@torch.no_grad()
def write(text, vec, scale, seed):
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
        g = model.generate(x, max_new_tokens=35, do_sample=True, temperature=0.7, top_p=0.9,
                           repetition_penalty=1.3, pad_token_id=tok.eos_token_id)
    finally:
        for h in hs: h.remove()
    return tok.decode(g[0, x.shape[1]:], skip_special_tokens=True)


out = {}
for name, (a, b, ans) in THEMES.items():
    fa, fb = firing(a), firing(b)
    g, _, _ = trace(model, tok, a, answer=ans, log=quiet)
    tot = {}
    for n in g.nodes:
        if n["kind"] == "feature": tot[(n["layer"], n["feature"])] = tot.get((n["layer"], n["feature"]), 0) + n["influence"]
    feats = [k for k in sorted(tot, key=lambda k: -tot[k]) if k not in fb][:5]
    peak = {k: max(v for _, v in fa[k]) for k in feats}
    vec = {}
    for (l, i), v in peak.items(): vec[l] = vec.get(l, 0) + v * decoder_row(l, i)
    print(f"\n===== {name}: answer {tok.decode(g.nodes[0]['token']) if 'token' in g.nodes[0] else ''}")
    for (l, i) in feats: print(f"   L{l} #{i} says {says(model, tok, l, i, 6)}")
    rows = []
    for s in [1.0, 1.5]:
        for p in PROMPTS:
            for seed in range(2):
                t = write(p, vec, s, seed); rows.append(dict(scale=s, prompt=p, seed=seed, text=t))
                print(f"   x{s} {p}{t!r}")
    out[name] = dict(features=[dict(layer=l, feature=i, peak=r3(peak[(l, i)]), says=says(model, tok, l, i, 6)) for l, i in feats], samples=rows)
json.dump(out, open("out/14_themes.json", "w"), indent=1, default=str)
print("\nsaved out/14_themes.json")
