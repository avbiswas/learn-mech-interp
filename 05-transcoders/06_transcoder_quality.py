"""How good are the transcoders? For each of Qwen3-0.6B's 28 layers, on Wikipedia text:

- active features per word (L0): how many of the 163,840 fire;
- unexplained variance: how much of the real MLP output the transcoder's rebuild misses
  (sum of squared error / variance of the MLP output; 0 = perfect, 1 = no better than the average);
- next-word check: swap ONE layer's MLP for its transcoder and see how often the top next word stays the same;
  then swap ALL 28 at once, with no error terms: the full "replacement model".

The first token of every text is skipped: in Qwen3 it is an "attention sink" with huge activations,
and the tracing code leaves it as error too.
"""
import torch
from safetensors import safe_open
from tracing import load, corpus, transcoder_path, N_LAYERS, N_FEATURES
from common import save, r3, SERIES, MUTED, INK
import matplotlib.pyplot as plt

torch.set_grad_enabled(False)
model, tok = load()
tok.padding_side = "right"
texts = corpus(64)
batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
keep = batch.attention_mask.bool().clone(); keep[:, 0] = False

ins, outs = {}, {}
def grab(l):
    def f(m, a, o): ins[l], outs[l] = a[0], o
    return f
hooks = [model.model.layers[l].mlp.register_forward_hook(grab(l)) for l in range(N_LAYERS)]
logits = model(**batch).logits
for h in hooks: h.remove()
real_top = logits.argmax(-1)

rows = []
for l in range(N_LAYERS):
    with safe_open(transcoder_path(l), "pt") as f:
        W_enc, b_enc, W_dec, b_dec = (f.get_tensor(k) for k in ["W_enc", "b_enc", "W_dec", "b_dec"])
    x, y = ins[l][keep], outs[l][keep]                                     # (words, 1024)
    rebuilt, l0 = b_dec.float().expand_as(y).clone(), torch.zeros(len(x))
    for i in range(0, N_FEATURES, 16384):                                  # in chunks, to keep memory low
        a = torch.relu(x @ W_enc[i:i + 16384].float().T + b_enc[i:i + 16384].float())
        rebuilt += a @ W_dec[i:i + 16384].float(); l0 += (a > 0).sum(-1)
    fvu = ((y - rebuilt).pow(2).sum() / (y - y.mean(0)).pow(2).sum()).item()

    full = torch.zeros_like(outs[l]); full[keep] = rebuilt; full[~keep] = outs[l][~keep]
    h = model.model.layers[l].mlp.register_forward_hook(lambda m, a, o: full)
    same = (model(**batch).logits.argmax(-1) == real_top)[keep].float().mean().item()
    h.remove()
    rows.append(dict(layer=l, l0=r3(l0.mean()), unexplained=r3(fvu), same_top_word=r3(same)))
    print(f"layer {l:2d}: {l0.mean():5.1f} active per word, unexplained variance {fvu:.3f}, top next word unchanged {same:.1%}")

# the full replacement model: every MLP is its transcoder (the sink token keeps its real MLP output)
def swap(l):
    def f(m, a, o):
        x, out = a[0][keep], o.clone()
        with safe_open(transcoder_path(l), "pt") as fl:
            W_enc, b_enc, W_dec, b_dec = (fl.get_tensor(k) for k in ["W_enc", "b_enc", "W_dec", "b_dec"])
        rebuilt = b_dec.float().expand(len(x), -1).clone()
        for i in range(0, N_FEATURES, 16384):
            rebuilt += torch.relu(x @ W_enc[i:i + 16384].float().T + b_enc[i:i + 16384].float()) @ W_dec[i:i + 16384].float()
        out[keep] = rebuilt
        return out
    return f
hooks = [model.model.layers[l].mlp.register_forward_hook(swap(l)) for l in range(N_LAYERS)]
all_same = (model(**batch).logits.argmax(-1) == real_top)[keep].float().mean().item()
for h in hooks: h.remove()
print(f"all 28 layers swapped: top next word unchanged {all_same:.1%}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
L = [r["layer"] for r in rows]
ax[0].bar(L, [r["unexplained"] for r in rows], color=SERIES[0]); ax[0].set_title("unexplained variance of the MLP output"); ax[0].set_xlabel("layer")
ax[1].bar(L, [r["l0"] for r in rows], color=SERIES[2]); ax[1].set_title("active features per word (of 163,840)"); ax[1].set_xlabel("layer")
save("06_transcoder_quality", dict(n_texts=len(texts), n_words=int(keep.sum()), all_layers_same_top_word=r3(all_same), layers=rows), fig)
