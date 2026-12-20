"""Live circuits demo: GPT-2 small runs on every keystroke, the page draws what its heads do.

    cd 04-circuits && uv run python live/server.py      then open http://localhost:7311

Only the standard library plus torch/transformers. Endpoints:
    POST /api/run  {text, rewire, off: [[layer, head], ...]}   -> tokens, every head's attention, predictions,
                                                                  how active each head is on this prompt,
                                                                  what the previous-word heads carry
    POST /api/ov   {text, layer, head, pos, rewire, off}        -> what one head writes at one position
"""
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import load, head_weights, N_LAYERS, N_HEADS

tok, model = load()
W_E = model.transformer.wte.weight
W_U = (W_E * model.transformer.ln_f.weight).T            # residual -> word scores, with the final layer norm's scale
block0 = model.transformer.h[0]
MAX_TOKENS = 48
BOS = tok.bos_token_id                                   # <|endoftext|>, where resting heads park their attention

# Head roles, found by the scripts in this folder (see README)
ROLES = {
    "copy-finder": [(0, 5), (3, 0), (0, 1)],                             # 01: duplicate-token heads
    "previous-word": [(4, 11), (1, 0), (2, 2), (3, 3), (3, 7)],          # 03: step 1 (4.11 + backups)
    "induction": [(5, 5), (6, 9), (7, 10), (5, 1), (7, 2)],              # 03: step 2
    "copier": [(8, 1), (9, 9), (9, 6), (10, 0)],                         # 02: OV copies what it looks at
    "suppressor": [(10, 7), (11, 10), (8, 10)],                          # 02: OV pushes it down
}
STEP1 = ROLES["previous-word"]


def forward(ids, rewire=False, off=()):
    """One run. rewire: the previous-word heads copy the token TWO back. off: heads whose output is zeroed."""
    values, outputs, final = {}, {}, {}
    def grab(l):
        return lambda m, a, o: values.__setitem__(l, o[..., 2 * 768:])
    def pre(l):
        def f(m, a):
            z = a[0].clone()
            if rewire:
                for L, h in STEP1:
                    if L == l:
                        v = values[l][..., h * 64:(h + 1) * 64]
                        z[..., h * 64:(h + 1) * 64] = torch.cat([v[:, :1].expand(-1, 2, -1), v[:, :-2]], 1)
            for L, h in off:
                if L == l: z[..., h * 64:(h + 1) * 64] = 0
            outputs[l] = z
            return (z,)
        return f
    hooks = [b.attn.c_attn.register_forward_hook(grab(l)) for l, b in enumerate(model.transformer.h)]
    hooks += [b.attn.c_proj.register_forward_pre_hook(pre(l)) for l, b in enumerate(model.transformer.h)]
    hooks.append(model.transformer.ln_f.register_forward_pre_hook(lambda m, a: final.__setitem__(0, a[0])))
    with torch.no_grad():
        out = model(ids, output_attentions=True)
    for hk in hooks: hk.remove()
    out.head_outputs, out.final_resid = outputs, final[0]
    return out, values


def encode(text):
    ids = [BOS] + tok(text).input_ids[: MAX_TOKENS - 1]
    return torch.tensor([ids])


def show(t):
    return "⟨start⟩" if t == BOS else tok.decode([t])


def run(text, rewire=False, off=()):
    ids = encode(text)
    T = ids.shape[1]
    out, values = forward(ids, rewire, off)
    A = torch.stack([a[0] for a in out.attentions])                       # (12, 12, T, T)
    probs = out.logits[0].softmax(-1)
    top = probs.topk(3, -1)
    toks = ids[0].tolist()

    # for each position: where did the current word occur before, and what came after it then?
    # Compared as words, not token ids: "Harry" at the start and " Harry" later are different tokens.
    words = [tok.decode([t]).strip().lower() for t in toks]
    earlier = [[j for j in range(1, i) if words[j] == words[i] and words[i]] for i in range(T)]
    copy_target = [e[-1] + 1 if e else -1 for e in earlier]

    # how active each head is on THIS prompt, for each kind of job
    prev = torch.stack([A[:, :, i, i - 1] for i in range(2, T)], -1).mean(-1) if T > 2 else torch.zeros(12, 12)
    rows = [i for i in range(T) if earlier[i]]
    dup = torch.stack([A[:, :, i, earlier[i]].sum(-1) for i in rows], -1).mean(-1) if rows else torch.zeros(12, 12)
    ind = torch.stack([A[:, :, i, [j + 1 for j in earlier[i]]].sum(-1) for i in rows], -1).mean(-1) if rows else torch.zeros(12, 12)
    awake = 1 - A[:, :, 1:, 0].mean(-1)                                    # not resting on the start token

    # direct effect of each head on the model's top guess at each position (direct logit attribution):
    # the head's output, through the final layer norm (scale taken from the real run) and the unembedding
    resid = out.final_resid[0]                                             # (T, 768), before the final layer norm
    sigma = (resid.var(-1, unbiased=False) + model.transformer.ln_f.eps).sqrt()
    guess = top.indices[:, 0]                                              # (T,)
    readout = W_U.T[guess] - W_U.T.mean(0)                                 # (T, 768): guess vs the average word
    dla = torch.zeros(N_LAYERS, N_HEADS, T)
    for l in range(N_LAYERS):
        z = out.head_outputs[l][0].view(T, N_HEADS, 64)
        for h in range(N_HEADS):
            o = z[:, h] @ head_weights(model, l, h)["W_O"]                  # (T, 768)
            o = o - o.mean(-1, keepdim=True)
            dla[l, h] = (o * readout).sum(-1) / sigma

    # what each previous-word head carries at each position: compare its output with what it would write
    # for each word of the prompt (by weights), and name the closest word
    carries = {}
    X = W_E[ids[0]] + model.transformer.wpe.weight[:T].mean(0)
    X = X + block0.mlp(block0.ln_2(X))
    for l, h in STEP1[:1]:
        w = head_weights(model, l, h)
        ln = model.transformer.h[l].ln_1
        per_word = ln(X) @ w["W_V"] @ w["W_O"]                             # (T, 768): "the word before me was X"
        a = A[l, h].clone(); a[:, 0] = 0
        actual = (a @ (values[l][0, :, h * 64:(h + 1) * 64] - w["b_V"])) @ w["W_O"]
        sim = torch.nn.functional.cosine_similarity(actual[:, None], per_word[None], dim=-1)
        sim[:, 0] = -1
        if rewire:                                                         # rewired: it copies two back
            carries[f"{l}.{h}"] = [toks[i - 2] if i >= 2 else -1 for i in range(T)]
        else:
            carries[f"{l}.{h}"] = [toks[int(j)] if i > 0 else -1 for i, j in enumerate(sim.argmax(-1))]
    carries = {k: [show(t) if t >= 0 else None for t in v] for k, v in carries.items()}

    return {
        "tokens": [show(t) for t in toks],
        "attn": (A * 100).round().to(torch.int8).tolist(),
        "pred": [[[show(int(i)), round(float(p), 3)] for i, p in zip(top.indices[t], top.values[t])] for t in range(T)],
        "copy_target": copy_target,
        "activity": {"prev": prev.tolist(), "dup": dup.tolist(), "ind": ind.tolist(), "awake": awake.tolist()},
        "roles": {k: [[l, h] for l, h in v] for k, v in ROLES.items()},
        "carries": carries,
        "dla": dla.round(decimals=2).tolist(),
        "truncated": len(tok(text).input_ids) > MAX_TOKENS - 1,
    }


def ov(text, layer, head, pos, rewire=False, off=()):
    """What one head writes at one position, in words. The start token and the value bias are left out:
    together they are a constant the head writes whatever it reads."""
    ids = encode(text)
    out, values = forward(ids, rewire, off)
    a = out.attentions[layer][0, head, pos].clone()
    w = head_weights(model, layer, head)
    a_words = a.clone(); a_words[0] = 0
    written = (a_words @ (values[layer][0, :, head * 64:(head + 1) * 64] - w["b_V"])) @ w["W_O"]
    scores = written @ W_U
    up, down = scores.topk(6), (-scores).topk(6)
    return {"looks": [[int(i), round(float(a[i]), 3)] for i in a.topk(4).indices],
            "up": [[show(int(i)), round(float(s), 2)] for s, i in zip(up.values, up.indices)],
            "down": [[show(int(i)), round(float(-s), 2)] for s, i in zip(down.values, down.indices)]}


HERE = os.path.dirname(os.path.abspath(__file__))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, kind):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = "index.html" if self.path.split("?")[0] in ("/", "/index.html") else None
        if path is None:
            return self.send(404, b"not found", "text/plain")
        with open(os.path.join(HERE, path), "rb") as f:
            self.send(200, f.read(), "text/html; charset=utf-8")

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        off = [tuple(x) for x in req.get("off", [])]
        try:
            if self.path == "/api/run":
                res = run(req.get("text", ""), req.get("rewire", False), off)
            elif self.path == "/api/ov":
                res = ov(req.get("text", ""), int(req["layer"]), int(req["head"]), int(req["pos"]), req.get("rewire", False), off)
            else:
                return self.send(404, b"not found", "text/plain")
        except Exception as e:
            return self.send(500, json.dumps({"error": str(e)}).encode(), "application/json")
        self.send(200, json.dumps(res).encode(), "application/json")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7311))
    print(f"Circuits live demo on http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
