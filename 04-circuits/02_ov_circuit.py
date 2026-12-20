"""1b. The OV circuit: can we read WHAT a head writes from its weights alone?

Once a head has decided where to look (QK), it copies something from that token into the current one:
    word -> embedding -> W_V -> W_O -> residual stream -> W_U -> a change to every word's score.
Chained together this is a vocabulary x vocabulary table: "if I look at word X, I push word Y up (or down)".

From the weights: build the table for 2,000 ordinary words and ask, for each word, where does the word ITSELF land
in what the head writes? Top 10 = the head copies it; bottom 10 = the head suppresses it.
    OV score = share of words copied - share of words suppressed     (+1 copier, -1 suppressor)
The table uses the "effective embedding" (word + average position, after the first MLP), the head's own layer norm,
and removes what the head writes whatever it reads (the average row). Without these, a few odd words dominate.
For comparison we also compute the classic shortcut, the eigenvalues of W_E W_V W_O W_U (Σλ / Σ|λ|), which skips
the layer norm and the first MLP.

Then we check by running: on random tokens repeated twice, when a head looks at a token, does its output push that
same token up or down? (z-score of that token among all 50,257, after removing the head's average output.)
"""
import torch, matplotlib.pyplot as plt
from common import load, head_weights, save, r3, N_LAYERS, N_HEADS, SERIES, MUTED, INK

tok, model = load()
W_E, W_pos = model.transformer.wte.weight, model.transformer.wpe.weight     # GPT-2 reads out with W_U = W_E^T
block0 = model.transformer.h[0]
effective = lambda X: X + block0.mlp(block0.ln_2(X))
words = torch.arange(1000, 3000)                                            # 2,000 ordinary tokens
X = effective(W_E[words] + W_pos[:64].mean(0))


def ov_table(layer, head):
    """Rows: the word the head looks at. Columns: how much it pushes each of the 50,257 words."""
    w, ln = head_weights(model, layer, head), model.transformer.h[layer].ln_1
    table = ln(X) @ w["W_V"] @ w["W_O"] @ W_E.T
    return table - table.mean(0, keepdim=True)


# 1. From the weights: OV score for every head, plus the eigenvalue shortcut
ov_score, eig_score = torch.zeros(N_LAYERS, N_HEADS), torch.zeros(N_LAYERS, N_HEADS)
for l in range(N_LAYERS):
    for h in range(N_HEADS):
        table = ov_table(l, h)
        own = table[torch.arange(len(words)), words]
        rank = (table > own[:, None]).sum(-1)                               # 0 = pushed up the most
        ov_score[l, h] = (rank < 10).float().mean() - (rank >= table.shape[1] - 10).float().mean()
        w = head_weights(model, l, h)
        ev = torch.linalg.eigvals((w["W_O"] @ W_E.T @ W_E @ w["W_V"]).double())
        eig_score[l, h] = ev.real.sum() / ev.abs().sum()


# 2. What a copier (6.9) and a suppressor (10.7) write, for a few words
def writes(layer, head, word, k=5):
    w, ln = head_weights(model, layer, head), model.transformer.h[layer].ln_1
    x = effective(W_E[tok(word).input_ids[0]] + W_pos[:64].mean(0))
    change = ln(x) @ w["W_V"] @ w["W_O"] @ W_E.T - (ln(X) @ w["W_V"] @ w["W_O"] @ W_E.T).mean(0)
    return {"up": [tok.decode(i) for i in change.topk(k).indices], "down": [tok.decode(i) for i in (-change).topk(k).indices]}


examples = {f"{l}.{h}": {wd: writes(l, h, wd) for wd in [" Paris", " banana", " seven", " guitar"]} for l, h in [(6, 9), (10, 7)]}

# 3. Running check. Record each head's output at every position, then look up the token it attended to most.
torch.manual_seed(0)
half = torch.randint(1000, 20000, (16, 50))
ids = torch.cat([half, half], 1)
z = {}
hooks = [b.attn.c_proj.register_forward_pre_hook(lambda m, a, l=l: z.__setitem__(l, a[0])) for l, b in enumerate(model.transformer.h)]
attn = model(ids, output_attentions=True).attentions
for hk in hooks: hk.remove()

push_running = torch.full((N_LAYERS, N_HEADS), float("nan"))
for l in range(N_LAYERS):
    for h in range(N_HEADS):
        w = head_weights(model, l, h)
        out = z[l][:, 1:, h * 64:(h + 1) * 64] @ w["W_O"]
        logits = (out - out.mean((0, 1))) @ W_E.T                           # remove what it writes regardless
        looked_at = attn[l][:, h, 1:].argmax(-1)
        keep = looked_at > 0                                                # skip queries resting on the sink
        if keep.float().mean() < 0.1: continue                              # a head that mostly rests: no verdict
        own = logits.gather(2, ids.gather(1, looked_at)[..., None])[..., 0]
        push_running[l, h] = ((own - logits.mean(-1)) / logits.std(-1))[keep].mean()

# 4. Live: one sentence, one copier, one suppressor
sentence = "<|endoftext|>The password is tulip. Remember, the password is"
ids_s = tok(sentence, return_tensors="pt").input_ids
z = {}
hooks = [model.transformer.h[l].attn.c_proj.register_forward_pre_hook(lambda m, a, l=l: z.__setitem__(l, a[0])) for l in (7, 10)]
out = model(ids_s, output_attentions=True)
for hk in hooks: hk.remove()
live = {}
for l, h in [(7, 10), (10, 7)]:
    a, w = out.attentions[l][0, h, -1], head_weights(model, l, h)
    wr = z[l][0, -1, h * 64:(h + 1) * 64] @ w["W_O"] @ W_E.T
    live[f"{l}.{h}"] = {"looks_at": [(tok.decode(ids_s[0, i]), r3(a[i])) for i in a.topk(2).indices],
                        "up": [tok.decode(i) for i in wr.topk(3).indices], "down": [tok.decode(i) for i in (-wr).topk(3).indices]}

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.3})
im = ax[0].imshow(ov_score, cmap="berlin", vmin=-1, vmax=1)
ax[0].set(xlabel="head", ylabel="layer", title="OV score from the weights (red copies, blue suppresses)")
ax[0].set_xticks(range(N_HEADS)); ax[0].set_yticks(range(N_LAYERS))
plt.colorbar(im, ax=ax[0], fraction=0.046)
x, y = ov_score.flatten(), push_running.flatten()
ok = ~y.isnan()
ax[1].scatter(x[ok], y[ok], s=18, color=SERIES[0], alpha=0.7)
for l, h in [(6, 9), (7, 10), (9, 9), (10, 7), (11, 10)]:
    i = l * N_HEADS + h
    ax[1].annotate(f"{l}.{h}", (x[i], y[i]), xytext=(5, 2), textcoords="offset points", fontsize=9, color=INK)
ax[1].axhline(0, color=MUTED, lw=1, ls="--"); ax[1].axvline(0, color=MUTED, lw=1, ls="--")
ax[1].set(xlabel="OV score (weights only)", ylabel="running: push on the word it looked at (z-score)",
          title="Predicting 'copy what I look at' from the weights")
r_table = torch.corrcoef(torch.stack([x[ok], y[ok]]))[0, 1]
r_eig = torch.corrcoef(torch.stack([eig_score.flatten()[ok], y[ok]]))[0, 1]
save("02_ov_circuit", {
    "ov_score": [[r3(v) for v in row] for row in ov_score.tolist()],
    "eigenvalue_score": [[r3(v) for v in row] for row in eig_score.tolist()],
    "push_when_running": [[None if v != v else r3(v) for v in row] for row in push_running.tolist()],
    "heads_compared": int(ok.sum()), "r_ov_score_vs_running": r3(r_table), "r_eigenvalue_vs_running": r3(r_eig),
    "what_heads_write": examples, "live": live}, fig)

print(f"weights vs running over {int(ok.sum())} heads: OV table r = {r_table:.2f}, eigenvalue shortcut r = {r_eig:.2f}")
for name, s in [("copiers", ov_score), ("suppressors", -ov_score)]:
    print(f"top {name}:", [(f"{i // N_HEADS}.{i % N_HEADS}", r3(ov_score.flatten()[i]), "eig", r3(eig_score.flatten()[i]),
                             "running", r3(push_running.flatten()[i])) for i in s.flatten().topk(4).indices])
for head, table in examples.items():
    print(f"head {head}:")
    for wd, t in table.items(): print(f"   looks at{wd!r:10} -> up {t['up']}   down {t['down'][:3]}")
print("live:", live)
