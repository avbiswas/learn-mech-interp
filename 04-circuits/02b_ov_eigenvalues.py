"""1b, up close: why does the eigenvalue shortcut for OV circuits get some heads wrong?

The OV circuit of a head, word to word, is the matrix  M = W_E W_V W_O W_U   (50,257 x 50,257, but rank <= 64).
Row = the word the head looks at, column = how much it pushes each word's score.

The classic shortcut (from "A Mathematical Framework for Transformer Circuits") looks at M's eigenvalues.
M is huge, but its non-zero eigenvalues are the same as those of the 64 x 64 matrix  W_O W_U W_E W_V
(eig(AB) = eig(BA) for the non-zero ones). An eigenvector is a direction that comes out pointing the same way:
    positive real eigenvalue  -> what goes in comes out (copy)
    negative real eigenvalue  -> what goes in comes out flipped (suppress)
    complex eigenvalue        -> it comes out rotated (the head writes something else)
Score = sum(eigenvalues) / sum(|eigenvalues|), from -1 (all flipped) to +1 (all copied).
Useful fact: sum(eigenvalues) = trace(M) = the sum, over every word, of how much the word pushes ITSELF.

On the raw matrix, one eigenvalue is often huge, and its eigenvector is mostly "every word at once": a push on all
50,257 words equally, which never changes a prediction. It still counts in the score (see "giant" below).

Our OV score (02_ov_circuit.py) differs in two ways, and here we separate them:
  (1) the matrix: effective embedding (word + average position + first MLP), the head's layer norm, and the
      head's constant output removed, instead of the raw embedding;
  (2) the question: "is the word's own score in the top 10 of its row?" (a rank, per word) instead of a sum of
      raw self-pushes over all words (one big total, which a few loud words can dominate).
So we compute a third score: the eigenvalue score of the corrected matrix (1 without 2).
"""
import json, os, torch
from common import load, head_weights, save, r3, N_LAYERS, N_HEADS, OUT

tok, model = load()
W_E, W_pos = model.transformer.wte.weight, model.transformer.wpe.weight
block0 = model.transformer.h[0]
words = torch.arange(1000, 3000)
X = W_E[words] + W_pos[:64].mean(0)
X = X + block0.mlp(block0.ln_2(X))
ov = json.load(open(os.path.join(OUT, "02_ov_circuit.json")))


def eig_raw(l, h):
    w = head_weights(model, l, h)
    return torch.linalg.eigvals((w["W_O"] @ W_E.T @ W_E @ w["W_V"]).double())


def eig_fixed(l, h):
    """Eigenvalues of the 2,000 x 2,000 table our OV score reads (rows: effective embedding through the head's
    layer norm, constant output removed; columns: the same 2,000 words' scores)."""
    w = head_weights(model, l, h)
    Xn = model.transformer.h[l].ln_1(X)
    Xn = Xn - Xn.mean(0)
    return torch.linalg.eigvals((w["W_O"] @ W_E[words].T @ Xn @ w["W_V"]).double())


def raw_self(l, h):
    """Per word, on the raw matrix: its own score, and the rank of its own score in its row (0 = top)."""
    w = head_weights(model, l, h)
    table = W_E[words] @ w["W_V"] @ w["W_O"] @ W_E.T
    own = table[torch.arange(len(words)), words]
    rank = (table > own[:, None]).sum(-1)
    return own, rank


score = lambda ev: float(ev.real.sum() / ev.abs().sum())


def giant(l, h):
    """The raw matrix's largest eigenvalue: its share of all |λ|, how much of its eigenvector (over words) is the
    same number for every word ("push every word up equally", which never changes a prediction), and the score
    without it."""
    w = head_weights(model, l, h)
    W_V, W_O, E = w["W_V"].double(), w["W_O"].double(), W_E.double()
    ev, U = torch.linalg.eig(W_O @ E.T @ E @ W_V)
    i = int(ev.abs().argmax())
    v = E @ W_V @ U[:, i].real                                              # the eigenvector, one number per word
    rest = torch.cat([ev[:i], ev[i + 1:]])
    return {"value": r3(ev[i].real), "share": r3(ev[i].abs() / ev.abs().sum()),
            "all_same": r3(v.mean() ** 2 / (v ** 2).mean()), "score_without": r3(score(rest))}
fixed = torch.tensor([[score(eig_fixed(l, h)) for h in range(N_HEADS)] for l in range(N_LAYERS)])
push = torch.tensor([[float("nan") if v is None else v for v in row] for row in ov["push_when_running"]])
ok = ~push.isnan().flatten()
corr = lambda a: r3(torch.corrcoef(torch.stack([torch.tensor(a).flatten()[ok], push.flatten()[ok]]))[0, 1])

heads = {}
for l, h in [(6, 9), (7, 10), (10, 7), (11, 10)]:
    er, ef = eig_raw(l, h), eig_fixed(l, h)
    own, rank = raw_self(l, h)
    heads[f"{l}.{h}"] = {
        "raw": [[r3(z.real), r3(z.imag)] for z in er], "fixed": [[r3(z.real), r3(z.imag)] for z in ef],
        "score_raw": r3(score(er)), "score_fixed": r3(score(ef)), "ov_score": ov["ov_score"][l][h],
        "push_running": ov["push_when_running"][l][h],
        "giant": giant(l, h), "raw_self_positive": r3((own > 0).float().mean()), "raw_self_top10": r3((rank < 10).float().mean()),
        "raw_self_bottom10": r3((rank >= W_E.shape[0] - 10).float().mean())}
    print(f"{l}.{h}: eig raw {score(er):+.2f}  eig fixed {score(ef):+.2f}  OV score {ov['ov_score'][l][h]:+.2f}  "
          f"running {ov['push_when_running'][l][h]}  | raw matrix: self-push > 0 for {(own > 0).float().mean():.0%}, "
          f"top 10 for {(rank < 10).float().mean():.0%}, bottom 10 for {(rank >= W_E.shape[0] - 10).float().mean():.0%}")

# Which correction matters? Add them one at a time (the rows fed in; columns are always the 2,000 words' scores).
def rows(l, step):
    x = W_E[words] if step == 0 else (W_E[words] + W_pos[:64].mean(0)) if step == 1 else X
    if step >= 3: x = model.transformer.h[l].ln_1(x)
    if step >= 4: x = x - x.mean(0)
    return x
STEPS = ["raw embedding", "+ average position", "+ first MLP", "+ the head's layer norm", "+ remove constant output"]
steps = []
for k, name in enumerate(STEPS):
    sc = torch.zeros(N_LAYERS, N_HEADS)
    for l in range(N_LAYERS):
        for h in range(N_HEADS):
            w = head_weights(model, l, h)
            sc[l, h] = score(torch.linalg.eigvals((w["W_O"] @ W_E[words].T @ rows(l, k) @ w["W_V"]).double()))
    steps.append(dict(step=name, r=corr(sc.tolist()), **{f"{l}.{h}": r3(sc[l, h]) for l, h in [(6, 9), (7, 10), (10, 7), (11, 10)]}))
    print(steps[-1])

result = {"heads": heads, "steps": steps, "eigen_fixed_score": [[r3(v) for v in r] for r in fixed.tolist()],
          "r_eig_raw": corr(ov["eigenvalue_score"]), "r_eig_fixed": corr(fixed.tolist()), "r_ov_score": corr(ov["ov_score"])}
print("correlation with running push:", {k: v for k, v in result.items() if k.startswith("r_")})
save("02b_ov_eigenvalues", result)
