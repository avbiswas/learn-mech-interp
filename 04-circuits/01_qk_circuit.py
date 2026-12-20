"""1a. The QK circuit: can we read WHERE a head looks from its weights alone?

Each head scores every (query token, key token) pair as  (x_q W_Q) · (x_k W_K).  Feed in token embeddings instead
of real activations and we get a table, token x token, of how much a word here wants to look at a word there,
without running the model.

The head we read: 0.5 (layer 0, head 5). Layer 0 reads the embeddings directly, so the table is (almost) exact.
For every head we ask the table one question: does a word most want to look at an earlier copy of ITSELF?
Then we run GPT-2 on 50 random tokens repeated twice and measure how much each token in the second half really
attends to a copy of itself: either itself (the same position) or its earlier copy. Weights prediction vs what
really happens. The table only sees words, not positions, so it cannot say WHICH copy wins; the split is saved too.
"""
import torch, matplotlib.pyplot as plt
from common import load, head_weights, save, r3, N_LAYERS, N_HEADS, SERIES, MUTED, INK

tok, model = load()
W_E, W_pos = model.transformer.wte.weight, model.transformer.wpe.weight
block0 = model.transformer.h[0]

# What a token looks like when it enters layer 0 (word + average position), and after the first MLP
# (later layers see the first MLP's output too; it is often treated as part of the embedding).
tokens = torch.arange(1000, 3000)                      # 2,000 ordinary tokens
X0 = W_E[tokens] + W_pos[:64].mean(0)
X1 = X0 + block0.mlp(block0.ln_2(X0))


def qk_table(layer, head, X):
    """Score of each query token (rows) for each key token (columns). The key bias is dropped: it adds the same
    amount to every key, so it never changes where the head looks."""
    w, ln = head_weights(model, layer, head), model.transformer.h[layer].ln_1
    return (ln(X) @ w["W_Q"] + w["b_Q"]) @ (ln(X) @ w["W_K"]).T


# 1. From the weights: for how many of the 2,000 words is the best-scoring key the word itself?
self_from_weights = torch.zeros(N_LAYERS, N_HEADS)
for l in range(N_LAYERS):
    for h in range(N_HEADS):
        table = qk_table(l, h, X0 if l == 0 else X1)
        self_from_weights[l, h] = (table.argmax(-1) == torch.arange(len(tokens))).float().mean()

# 2. From running: 50 random tokens, then the same 50 again. In the second half, attention to the earlier copy
#    (position q - 50) and to itself (position q).
torch.manual_seed(0)
half = torch.randint(1000, 20000, (8, 50))
attn = model(torch.cat([half, half], 1), output_attentions=True).attentions
q = torch.arange(50, 100)
to_copy = torch.stack([a[:, :, q, q - 50].mean((0, 2)) for a in attn])
to_itself = torch.stack([a[:, :, q, q].mean((0, 2)) for a in attn])
self_from_running = to_copy + to_itself

# 3. The table itself for head 0.5, on everyday words
words = [" cat", " dog", " Paris", " London", " pizza", " guitar", " river", " doctor", " seven", " blue"]
ids = torch.tensor([tok(w).input_ids[0] for w in words])
small = qk_table(0, 5, W_E[ids] + W_pos[:64].mean(0))
small = small - small.mean(-1, keepdim=True)          # per row, only differences matter (softmax)

# 4. A live sentence
sentence = "My cat likes fish. Every morning the cat"
ids_s = tok(sentence, return_tensors="pt").input_ids
a = model(ids_s, output_attentions=True).attentions[0][0, 5, -1]
live = [(tok.decode(t), r3(p)) for t, p in zip(ids_s[0], a)]

fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.35})
m = small.abs().max()
im = ax[0].imshow(small, cmap="berlin", vmin=-m, vmax=m)
ax[0].set_xticks(range(len(words)), [w.strip() for w in words], rotation=45)
ax[0].set_yticks(range(len(words)), [w.strip() for w in words])
ax[0].set(xlabel="key: the word being looked at", ylabel="query: the word doing the looking",
          title="Head 0.5's QK circuit, read from the weights")
plt.colorbar(im, ax=ax[0], fraction=0.046)
x, y = self_from_weights.flatten(), self_from_running.flatten()
ax[1].scatter(x, y, s=18, color=SERIES[0], alpha=0.7)
labels = {(0, 5): (-28, 6), (0, 1): (-28, -12), (1, 11): (-34, -4), (3, 0): (6, -4), (0, 3): (6, -4), (0, 4): (6, -4), (0, 10): (6, -4)}
for (l, h), off in labels.items():
    i = l * N_HEADS + h
    ax[1].annotate(f"{l}.{h}", (x[i], y[i]), xytext=off, textcoords="offset points", fontsize=9, color=INK)
ax[1].set(xlabel="weights: share of words whose favourite key is themselves",
          ylabel="running: attention to the same token (itself or earlier copy)",
          title="Predicting 'look for my own token' from the weights")
save("01_qk_circuit", {
    "self_from_weights": [[r3(v) for v in r] for r in self_from_weights.tolist()],
    "self_from_running": [[r3(v) for v in r] for r in self_from_running.tolist()],
    "running_to_earlier_copy": [[r3(v) for v in r] for r in to_copy.tolist()],
    "running_to_itself": [[r3(v) for v in r] for r in to_itself.tolist()],
    "head_0.5_word_table": {"words": words, "scores": [[r3(v) for v in r] for r in small.tolist()]},
    "live_sentence_head_0.5_last_token": live}, fig)

print("From the weights, top heads:", [(f"{i // N_HEADS}.{i % N_HEADS}", r3(x[i]), "running", r3(y[i])) for i in x.topk(5).indices])
print("From running, top heads:   ", [(f"{i // N_HEADS}.{i % N_HEADS}", r3(y[i]), "weights", r3(x[i])) for i in y.topk(5).indices])
print("Correlation weights vs running, over 144 heads:", r3(torch.corrcoef(torch.stack([x, y]))[0, 1]))
for l, h in [(0, 5), (3, 0), (0, 1), (1, 11), (0, 10)]:
    print(f"  {l}.{h}: earlier copy {to_copy[l, h]:.2f}, itself {to_itself[l, h]:.2f}")
print("Head 0.5 in the live sentence, last ' cat' looks at:", sorted(live, key=lambda t: -t[1])[:3])
