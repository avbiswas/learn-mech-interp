"""2. The induction circuit: two heads that only work together.

    ... [Harry] [Potter] ... [Harry] -> ?      answer: [Potter]

Step 1, a previous-token head (4.11): at " Potter" it copies in "the word before me was Harry".
Step 2, an induction head (5.5, 6.9, 7.10, ...): at the second " Harry", its QUERY says "I am Harry", and the KEY it
        matches is the one that says "the word before me was Harry", which is written there by step 1. That is
        K-composition: one head's key reads another head's output. Its OV then copies that token: Potter.

(a) Running: find both kinds of head on random tokens repeated twice.
(b) Weights only: chain each earlier head's OV into the induction head's QK. For 2,000 words: when the query word
    is X, is the best-matching key "the word before me was X"? The heads that pass are the circuit's step 1.
(c) Interventions on the heads found in (b):
    - resample: give them the output they had on a different random sequence (the information is gone, but the
      output still looks normal). Control: 5 random heads from the same layers.
    - rewire: make them copy the token TWO back instead of one back. If the circuit is right, the induction heads
      should shift by one, and the model should predict the token after next.
    (Zeroing early heads is too blunt: zeroing ANY 6 early heads breaks the model about as much.)
"""
import random, torch, matplotlib.pyplot as plt
from common import load, head_weights, save, r3, N_LAYERS, N_HEADS, SERIES, MUTED, INK

tok, model = load()
W_E, W_pos = model.transformer.wte.weight, model.transformer.wpe.weight
block0 = model.transformer.h[0]
words = torch.arange(1000, 3000)
X = W_E[words] + W_pos[:64].mean(0)
X = X + block0.mlp(block0.ln_2(X))                                     # effective embedding (as in 01 and 02)

torch.manual_seed(0)
half = torch.randint(1000, 20000, (16, 50))
ids = torch.cat([half, half], 1)                                       # 50 random tokens, then the same 50 again
q = torch.arange(50, 100)


def scores(attn):
    """Previous-token score (attention to q-1) and induction score (to the token AFTER the earlier copy, q-49)."""
    prev = torch.stack([a[:, :, 1:].diagonal(0, -2, -1)[..., :].mean((0, 2)) for a in attn])
    induction = torch.stack([a[:, :, q, q - 49].mean((0, 2)) for a in attn])
    return prev, induction


def run(x, resample=None, rewire=(), shift=2):
    """Run on x. resample: {(layer, head): output to use instead}. rewire: heads that copy the token `shift` back
    instead of attending normally (their output becomes that token's value vector)."""
    values, outputs = {}, {}
    def grab_v(l):
        return lambda m, a, o: values.__setitem__(l, o[..., 2 * 768:])
    def pre(l):
        def f(m, a):
            z = a[0].clone()
            outputs[l] = a[0]
            for (L, h), t in (resample or {}).items():
                if L == l: z[..., h * 64:(h + 1) * 64] = t
            for L, h in rewire:
                if L == l:
                    v = values[l][..., h * 64:(h + 1) * 64]
                    z[..., h * 64:(h + 1) * 64] = torch.cat([v[:, :1].expand(-1, shift, -1), v[:, :-shift]], 1)
            return (z,)
        return f
    hooks = [b.attn.c_attn.register_forward_hook(grab_v(l)) for l, b in enumerate(model.transformer.h)]
    hooks += [b.attn.c_proj.register_forward_pre_hook(pre(l)) for l, b in enumerate(model.transformer.h)]
    out = model(x, output_attentions=True)
    for hk in hooks: hk.remove()
    return out, outputs


def measure(out):
    """On the repeated half: induction attention (to q-49), attention shifted by one (to q-48), and how often the
    model's top guess is the next token vs the token after next."""
    A = out.attentions
    guess = out.logits[:, 50:98].argmax(-1)
    return {"induction_attention": r3(torch.stack([A[l][:, h][:, q, q - 49].mean() for l, h in INDUCTION]).mean()),
            "attention_shifted_by_one": r3(torch.stack([A[l][:, h][:, q[1:], q[1:] - 48].mean() for l, h in INDUCTION]).mean()),
            "predicts_next_token": r3((guess == ids[:, 51:99]).float().mean()),
            "predicts_token_after_next": r3((guess == ids[:, 52:100]).float().mean())}


# (a) find the heads by running
clean, clean_outputs = run(ids)
prev, induction = scores(clean.attentions)
INDUCTION = [(int(i) // N_HEADS, int(i) % N_HEADS) for i in induction.flatten().topk(5).indices]
PREV = divmod(int(prev.flatten().argmax()), N_HEADS)


# (b) weights only: previous-token head's OV -> induction head's QK
def k_composition(prev_head, ind_head):
    """Share of words X for which the induction head's query for X best matches the key written by prev_head
    when the word before was X. The written vector is normalised: we ask which word it points to, not how loud."""
    p, i = head_weights(model, *prev_head), head_weights(model, *ind_head)
    written = model.transformer.h[prev_head[0]].ln_1(X) @ p["W_V"] @ p["W_O"]
    written = written / written.norm(dim=-1, keepdim=True)
    query = model.transformer.h[ind_head[0]].ln_1(X) @ i["W_Q"] + i["b_Q"]
    match = query @ (written @ i["W_K"]).T
    return (match.argmax(-1) == torch.arange(len(words))).float().mean().item()


earlier = [(l, h) for l in range(min(L for L, _ in INDUCTION)) for h in range(N_HEADS)]
kcomp = torch.tensor([[k_composition(e, ind) for e in earlier] for ind in INDUCTION])

# (c) interventions on the step-1 heads found from the weights
STEP1 = [e for e, v in zip(earlier, kcomp.mean(0)) if v > 0.5]
torch.manual_seed(1)
other = torch.randint(1000, 20000, (16, 50))
_, other_outputs = run(torch.cat([other, other], 1))
swap = lambda heads: {(l, h): other_outputs[l][..., h * 64:(h + 1) * 64] for l, h in heads}
random.seed(0)
pool = [e for e in earlier if e not in STEP1]
controls = [measure(run(ids, resample=swap(random.sample(pool, len(STEP1))))[0]) for _ in range(5)]
results = {
    "nothing changed": measure(clean),
    f"resample {PREV[0]}.{PREV[1]} only": measure(run(ids, resample=swap([PREV]))[0]),
    f"resample {len(STEP1)} random early heads (avg of 5)": {k: r3(sum(c[k] for c in controls) / 5) for k in controls[0]},
    f"resample the {len(STEP1)} step-1 heads": measure(run(ids, resample=swap(STEP1))[0]),
    f"rewire the {len(STEP1)} step-1 heads to look 2 back": measure(run(ids, rewire=STEP1)[0]),
}


# Live: a sentence the model has seen once, then its start again. Greedy, one token at a time.
def generate(prompt, n=12, **kw):
    x = tok(prompt, return_tensors="pt").input_ids
    for _ in range(n):
        x = torch.cat([x, run(x, **kw)[0].logits[:, -1:].argmax(-1)], 1)
    return tok.decode(x[0, len(tok(prompt).input_ids):])


prompt = "<|endoftext|>The old lighthouse keeper climbed the stairs every night to light the lamp for passing ships. The old"
live = {"prompt": prompt, "normal": generate(prompt), "rewired": generate(prompt, rewire=STEP1)}
sentence = "<|endoftext|>Harry Potter went to school. The next day, Harry"
ids_s = tok(sentence, return_tensors="pt").input_ids
out = model(ids_s, output_attentions=True)
live["harry"] = {f"{PREV[0]}.{PREV[1]}_at_Potter_looks_at": tok.decode(ids_s[0, out.attentions[PREV[0]][0, PREV[1], 2].argmax()]),
                 "induction_heads_at_last_Harry_look_at": {f"{l}.{h}": [(tok.decode(ids_s[0, i]), r3(out.attentions[l][0, h, -1, i]))
                                                           for i in out.attentions[l][0, h, -1].topk(2).indices] for l, h in INDUCTION[:3]}}

fig, ax = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.4})
im = ax[0].imshow(kcomp, cmap="magma", vmin=0, vmax=1, aspect="auto")
ax[0].set_yticks(range(len(INDUCTION)), [f"{l}.{h}" for l, h in INDUCTION])
ticks = [i for i, e in enumerate(earlier) if e[1] == 0 or e in STEP1]
ax[0].set_xticks(ticks, [f"{earlier[i][0]}.{earlier[i][1]}" for i in ticks], fontsize=8, rotation=90)
ax[0].set(xlabel="earlier head whose output the key reads (layer.head)", ylabel="induction head",
          title="From the weights: whose output do the induction heads' keys look for?")
plt.colorbar(im, ax=ax[0], fraction=0.03, label="share of words matched")
names = list(results)
yy = torch.arange(len(names)).float()
ax[1].barh(yy - 0.2, [results[k]["predicts_next_token"] for k in names], height=0.4, color=SERIES[0], label="predicts the next token")
ax[1].barh(yy + 0.2, [results[k]["predicts_token_after_next"] for k in names], height=0.4, color=SERIES[1], label="predicts the token after next")
short = ["normal", f"resample {PREV[0]}.{PREV[1]}", "resample 5 random\nearly heads", "resample the 5\nstep-1 heads", "rewire step-1 heads\nto look 2 back"]
ax[1].set_yticks(yy, short, fontsize=9)
ax[1].invert_yaxis()
ax[1].set(xlabel="share of the repeated half", xlim=(0, 1), title="Break or rewire step 1, and step 2 follows")
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9, frameon=False)
save("03_induction_circuit", {
    "previous_token_score": [[r3(v) for v in r] for r in prev.tolist()], "induction_score": [[r3(v) for v in r] for r in induction.tolist()],
    "previous_token_head": f"{PREV[0]}.{PREV[1]}", "induction_heads": [f"{l}.{h}" for l, h in INDUCTION],
    "step1_heads_from_weights": [f"{l}.{h}" for l, h in STEP1],
    "k_composition": {f"{l}.{h}": {f"{e[0]}.{e[1]}": r3(v) for e, v in zip(earlier, row)} for (l, h), row in zip(INDUCTION, kcomp.tolist())},
    "interventions": results, "live": live}, fig)

print(f"previous-token head: {PREV[0]}.{PREV[1]} ({prev[PREV]:.2f}); next best:",
      [(f"{i // N_HEADS}.{i % N_HEADS}", r3(prev.flatten()[i])) for i in prev.flatten().topk(4).indices[1:]])
print("induction heads:", [(f"{l}.{h}", r3(induction[l, h])) for l, h in INDUCTION])
for (l, h), row in zip(INDUCTION, kcomp):
    top = row.topk(4)
    print(f"  {l}.{h}'s key looks for the output of:", [(f"{earlier[i][0]}.{earlier[i][1]}", r3(v)) for v, i in zip(top.values, top.indices)])
print("step-1 heads (average match > 0.5):", [(f"{l}.{h}", "prev-token score", r3(prev[l, h])) for l, h in STEP1])
for k, v in results.items(): print(f"{k:48}", v)
print("live:", live)
