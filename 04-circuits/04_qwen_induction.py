"""Is the induction circuit a GPT-2 quirk? The same test on Qwen3-0.6B (2025, 28 layers x 16 heads).

Random tokens, repeated twice. On the second copy, an induction head at word X looks at the word that came
after X the first time; a previous-token head looks one word back. Same scores as 03 (a).

Note: Qwen3's first token works as an "attention sink" (like GPT-2's start token), and it has no start token
of its own, so the random sequence starts straight away.
"""
import torch, matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM
from common import save, r3, SERIES, MUTED, INK

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32, attn_implementation="eager").eval()
L, H = model.config.num_hidden_layers, model.config.num_attention_heads

torch.manual_seed(0)
half = torch.randint(1000, 30000, (16, 50))
ids = torch.cat([half, half], 1)
q = torch.arange(50, 100)
out = model(ids, output_attentions=True)

induction = torch.stack([a[:, :, q, q - 49].mean((0, 2)) for a in out.attentions])     # (L, H)
prev = torch.stack([a[:, :, q, q - 1].mean((0, 2)) for a in out.attentions])
guess = out.logits[:, 50:99].argmax(-1)
acc_second = (guess == ids[:, 51:100]).float().mean()
acc_first = (out.logits[:, :49].argmax(-1) == ids[:, 1:50]).float().mean()

name = lambda i: f"{i // H}.{i % H}"
top_ind = induction.flatten().topk(10)
top_prev = prev.flatten().topk(6)
print(f"next-word accuracy: first copy {acc_first:.3f}, second copy {acc_second:.3f}")
print("induction heads:", [(name(i), r3(v)) for v, i in zip(top_ind.values, top_ind.indices)])
print("previous-token heads:", [(name(i), r3(v)) for v, i in zip(top_prev.values, top_prev.indices)])
print("heads with induction score > 0.5:", int((induction > .5).sum()), "of", L * H)

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(prev.flatten(), induction.flatten(), s=14, color=MUTED, alpha=.6)
for v, i in zip(top_ind.values[:5], top_ind.indices[:5]):
    ax.scatter(prev.flatten()[i], v, s=30, color=SERIES[0]); ax.annotate(name(i), (prev.flatten()[i], v), xytext=(6, -3), textcoords="offset points", color=INK, fontsize=9)
for v, i in zip(top_prev.values[:4], top_prev.indices[:4]):
    ax.scatter(v, induction.flatten()[i], s=30, color=SERIES[3]); ax.annotate(name(i), (v, induction.flatten()[i]), xytext=(6, -3), textcoords="offset points", color=INK, fontsize=9)
ax.set_xlabel("attention to the previous word"); ax.set_ylabel("attention to the word after the earlier copy")
ax.set_title(f"Qwen3-0.6B, all {L * H} heads, on random words repeated twice")
save("04_qwen_induction", dict(
    accuracy_first_copy=r3(acc_first), accuracy_second_copy=r3(acc_second),
    induction_heads={name(i): r3(v) for v, i in zip(top_ind.values, top_ind.indices)},
    previous_token_heads={name(i): r3(v) for v, i in zip(top_prev.values, top_prev.indices)},
    n_induction_above_half=int((induction > .5).sum())), fig)
