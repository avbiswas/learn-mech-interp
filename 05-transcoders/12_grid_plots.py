"""Heatmaps of the swap grids from 10_grid.py: row = whose features we put in, column = which prompt.
Cell = probability of the row's answer. The diagonal is the normal answer."""
import json, numpy as np, matplotlib.pyplot as plt
from common import OUT, INK, MUTED

G = json.load(open(f"{OUT}/10_grid.json"))
for fam, d in G.items():
    it = d["items"]
    M = np.array([[d["p"][a] if a == b else d["grid"][f"{a}->{b}"]["p"] for b in it] for a in it])
    fig, ax = plt.subplots(figsize=(1 + 0.62 * len(it), 0.8 + 0.55 * len(it)))
    ax.imshow(M, cmap="magma", vmin=0, vmax=1)
    lab = [f"{x} ({d['answers'][x].strip()})" for x in it]
    ax.set_xticks(range(len(it)), it, rotation=45, ha="right"); ax.set_yticks(range(len(it)), lab)
    for i in range(len(it)):
        for j in range(len(it)):
            ax.text(j, i, f"{round(M[i, j] * 100)}" if M[i, j] >= 0.005 else "", ha="center", va="center",
                    fontsize=8, color="black" if M[i, j] > 0.6 else INK)
    ax.set_xlabel("prompt", color=MUTED); ax.set_ylabel("features put in (their answer)", color=MUTED)
    ax.grid(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/12_grid_{fam}.png", dpi=160); plt.close(fig)
    print("wrote", f"{OUT}/12_grid_{fam}.png")
