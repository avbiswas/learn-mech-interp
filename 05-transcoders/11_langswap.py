"""Swap a concept using only its language-free features (the ones shared by the English and Chinese graphs, 09 lang).
If 'the opposite of hot' starts saying 'slow' / '慢' in BOTH languages when we put the shared 'fast' features in,
the concept really lives in features that don't care about language.

    uv run python 11_langswap.py
"""
import json, torch
from tracing import load, record, encode, run_with_edits, N_LAYERS
from common import r3

model, tok = load()
R = json.load(open("out/09_strengthen.json"))["lang"]
P = {"hot": {"en": ("Fact: the opposite of hot is", " cold"), "zh": ("中文：热的反义词是“", "冷")},
     "big": {"en": ("Fact: the opposite of big is", " small"), "zh": ("中文：大的反义词是“", "小")},
     "fast": {"en": ("Fact: the opposite of fast is", " slow"), "zh": ("中文：快的反义词是“", "慢")},
     "happy": {"en": ("Fact: the opposite of happy is", " sad"), "zh": ("中文：快乐的反义词是“", "悲伤")}}


def firing(text):
    run, f_all = record(model, tok, text), {}
    for l in range(N_LAYERS):
        f = encode(run, l)
        for p, i, a in zip(f.pos.tolist(), f.idx.tolist(), f.act.tolist()):
            f_all.setdefault((l, i), []).append((p, a))
    return f_all


shared = {c: [tuple(x) for x in R[c]["shared"]] for c in P}
out = []
for lang in ["en", "zh"]:
    for a in ["hot", "big", "fast"]:
        for b in ["hot", "big", "fast"]:
            if a == b: continue
            ta, tb = P[a][lang][0], P[b][lang][0]
            if len(tok(ta).input_ids) != len(tok(tb).input_ids): print("skip len", lang, a, b); continue
            fa, fb = firing(ta), firing(tb)
            ans = P[a][lang][1]
            edits = [(l, p, i, -v) for k in shared[b] if k in fb for (l, i) in [k] for p, v in fb[k]] + \
                    [(l, p, i, v) for k in shared[a] if k in fa for (l, i) in [k] for p, v in fa[k]]
            top, probs = run_with_edits(model, tok, tb, edits)
            p = r3(float(probs[tok.encode(ans)[0]]))
            # control: same edits but the 'on' part replaced by random features firing on A's prompt
            torch.manual_seed(0)
            cand = [k for k in fa if k not in fb]
            pick = [cand[j] for j in torch.randperm(len(cand))[:len(shared[a])]]
            ctrl = [(l, p_, i, -v) for k in shared[b] if k in fb for (l, i) in [k] for p_, v in fb[k]] + \
                   [(l, p_, i, v) for (l, i) in pick for p_, v in fa[(l, i)]]
            _, probs_c = run_with_edits(model, tok, tb, ctrl)
            pc = r3(float(probs_c[tok.encode(ans)[0]]))
            print(f"{lang}: '{a}' shared features into the '{b}' prompt -> P({ans!r}) = {p}  {top[:3]} | random control {pc}")
            out.append(dict(lang=lang, a=a, b=b, ans=ans, p=p, top=top[:3], control=pc))
json.dump(out, open("out/11_langswap.json", "w"), indent=1)
