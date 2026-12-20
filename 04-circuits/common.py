"""Shared pieces for the circuits experiments: GPT-2 small, its per-head weight matrices, the dark chart theme, JSON output."""
import json, os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

# Same palette as the other folders
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#1a1a19", "#f0efec", "#c3c2b7", "#898781", "#2c2c2a", "#383835"
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181"]
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "grid.color": GRID, "font.size": 11, "axes.titlesize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans",
})

N_LAYERS, N_HEADS, HEAD_DIM, D_MODEL = 12, 12, 64, 768


def load():
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32, attn_implementation="eager").eval()
    return tok, model


def head_weights(model, layer, head):
    """The four matrices of one head. GPT-2 stores them side by side; each head owns a 64-wide slice.
    Shapes: W_Q, W_K, W_V (768, 64) read from the residual stream; W_O (64, 768) writes back to it."""
    attn = model.transformer.h[layer].attn
    W, b = attn.c_attn.weight, attn.c_attn.bias            # (768, 3*768): queries | keys | values
    s = slice(head * HEAD_DIM, (head + 1) * HEAD_DIM)
    W_Q, W_K, W_V = (W[:, i * D_MODEL:(i + 1) * D_MODEL][:, s] for i in range(3))
    b_Q, b_K, b_V = (b[i * D_MODEL:(i + 1) * D_MODEL][s] for i in range(3))
    W_O = attn.c_proj.weight[s]
    return dict(W_Q=W_Q, W_K=W_K, W_V=W_V, W_O=W_O, b_Q=b_Q, b_K=b_K, b_V=b_V)


def save(name, data, fig=None):
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(data, f, indent=1)
    if fig is not None:
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=150, bbox_inches="tight")
        plt.close(fig)


r3 = lambda x: round(float(x), 3)
