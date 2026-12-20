"""Circuit tracing with transcoders on Qwen3-0.6B, from scratch.

The idea in four steps:
  1. Run the real model on a prompt and record what each layer sees.
  2. Swap every MLP for its transcoder: a dictionary of 163,840 features per layer,
     of which only a handful fire on any word. Whatever the transcoder misses is kept
     as an "error" term, so the swapped model still gives exactly the same answer.
  3. Freeze the attention patterns and the norms at the values they had on this prompt.
     Now every feature's input is a plain weighted sum of earlier features, so we can
     ask "how much did feature A push feature B?" with one backward pass.
  4. Start from the answer and walk backwards, keeping the features that matter most.
     That is the circuit.
"""
from dataclasses import dataclass, field
import os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import try_to_load_from_cache
from safetensors import safe_open

MODEL = "Qwen/Qwen3-0.6B"
TRANSCODERS = "mwhanna/qwen3-0.6b-transcoders-lowl0"
N_LAYERS, D_MODEL, N_FEATURES = 28, 1024, 163_840


def load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager")
    model.eval().requires_grad_(False)
    return model, tok


def transcoder_path(layer):
    p = try_to_load_from_cache(TRANSCODERS, f"layer_{layer}.safetensors")
    return p if isinstance(p, str) and os.path.exists(p) else None


def available_layers():
    return [l for l in range(N_LAYERS) if transcoder_path(l)]


# ---------- 1. record the real run ----------
@dataclass
class Run:
    ids: torch.Tensor                       # (T,)
    tokens: list
    scale_attn: list = field(default_factory=list)   # RMSNorm 1/rms before attention, per layer (T, 1)
    probs: list = field(default_factory=list)        # attention patterns (heads, T, T)
    scale_mlp: list = field(default_factory=list)    # RMSNorm 1/rms before the MLP
    mlp_in: list = field(default_factory=list)       # what the MLP (and the transcoder) reads (T, d)
    mlp_out: list = field(default_factory=list)      # what the MLP writes (T, d)
    scale_final: torch.Tensor = None
    logits: torch.Tensor = None


def rms_scale(x, eps=1e-6):
    return torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


@torch.no_grad()
def record(model, tok, text):
    ids = tok(text, return_tensors="pt").input_ids
    run = Run(ids=ids[0], tokens=[tok.decode(i) for i in ids[0]])
    def save_mlp(module, args, out):
        run.mlp_in.append(args[0][0]); run.mlp_out.append(out[0])
    hooks = []
    for layer in model.model.layers:
        hooks.append(layer.input_layernorm.register_forward_pre_hook(lambda m, a: run.scale_attn.append(rms_scale(a[0][0]))))
        hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(lambda m, a: run.scale_mlp.append(rms_scale(a[0][0]))))
        hooks.append(layer.mlp.register_forward_hook(save_mlp))
    hooks.append(model.model.norm.register_forward_pre_hook(lambda m, a: setattr(run, "scale_final", rms_scale(a[0][0]))))
    out = model(ids, output_attentions=True)
    for h in hooks: h.remove()
    run.probs = [a[0] for a in out.attentions]
    run.logits = out.logits[0]
    return run


# ---------- 2. the transcoder features on this prompt ----------
@dataclass
class Features:                 # the active features of one layer, on this prompt
    pos: torch.Tensor           # (n,) which word
    idx: torch.Tensor           # (n,) which feature
    act: torch.Tensor           # (n,) how strongly it fired
    w_enc: torch.Tensor         # (n, d) what each one reads
    b_enc: torch.Tensor         # (n,)
    w_dec: torch.Tensor         # (n, d) what each one writes
    b_dec: torch.Tensor         # (d,)
    error: torch.Tensor         # (T, d) what the transcoder misses: real MLP output minus its rebuild


@torch.no_grad()
def encode(run, layer):
    """Run one layer's transcoder on the recorded MLP input; keep only the features that fire."""
    x, y = run.mlp_in[layer], run.mlp_out[layer]
    path = transcoder_path(layer)
    if path is None:            # no transcoder for this layer yet: the whole MLP output counts as error
        z = torch.zeros(0, dtype=torch.long)
        return Features(z, z, torch.zeros(0), torch.zeros(0, D_MODEL), torch.zeros(0), torch.zeros(0, D_MODEL), torch.zeros(D_MODEL), y.clone())
    with safe_open(path, "pt") as f:
        W_enc, b_enc = f.get_tensor("W_enc"), f.get_tensor("b_enc").float()
        pre = torch.cat([x @ W_enc[i:i + 32768].float().T for i in range(0, N_FEATURES, 32768)], 1) + b_enc
        pre[0] = 0              # the first token is Qwen's "attention sink", with huge activations no transcoder models: leave it as error
        pos, idx = torch.nonzero(pre > 0, as_tuple=True)
        act = pre[pos, idx]
        W_dec = f.get_tensor("W_dec")
        w_dec, w_enc = W_dec[idx].float(), W_enc[idx].float()
        b_dec = f.get_tensor("b_dec").float()
    rebuilt = torch.zeros_like(y).index_add_(0, pos, act[:, None] * w_dec) + b_dec
    return Features(pos, idx, act, w_enc, b_enc[idx], w_dec, b_dec, y - rebuilt)


@torch.no_grad()
def decoder_row(layer, feature):
    with safe_open(transcoder_path(layer), "pt") as f:
        return f.get_slice("W_dec")[feature:feature + 1].float()[0]


# ---------- 3. the frozen replacement model ----------
class Replacement:
    """The model with MLPs swapped for transcoders and attention/norms frozen.
    Feature activations, token embeddings and error terms are the inputs ("leaves");
    everything downstream of them is linear, so gradients give exact direct effects."""

    def __init__(self, model, run, feats):
        self.model, self.run, self.feats = model, run, feats
        self.forward()

    @torch.enable_grad()
    def forward(self):
        m, run, T = self.model.model, self.run, len(self.run.ids)
        self.emb = m.embed_tokens(run.ids).detach().requires_grad_()
        self.acts = [f.act.clone().requires_grad_() for f in self.feats]
        self.errs = [f.error.clone().requires_grad_() for f in self.feats]
        self.pre = []                                  # pre-activation of every active feature, as a function of the leaves
        self.resid = []                                # residual stream entering each layer
        x = self.emb
        for l, layer in enumerate(m.layers):
            self.resid.append(x)
            att = layer.self_attn
            h = layer.input_layernorm.weight * (x * run.scale_attn[l])
            v = att.v_proj(h).view(T, -1, att.head_dim).transpose(0, 1)          # (kv_heads, T, 128)
            v = v.repeat_interleave(att.num_key_value_groups, 0)                 # (heads, T, 128)
            z = (run.probs[l] @ v).transpose(0, 1).reshape(T, -1)
            x = x + att.o_proj(z)
            mlp_in = layer.post_attention_layernorm.weight * (x * run.scale_mlp[l])
            f = self.feats[l]
            self.pre.append((mlp_in[f.pos] * f.w_enc).sum(-1) + f.b_enc)
            out = torch.zeros(T, D_MODEL).index_add(0, f.pos, self.acts[l][:, None] * f.w_dec) + f.b_dec + self.errs[l]
            x = x + out
        self.final = m.norm.weight * (x * run.scale_final)
        self.logits = self.final @ self.model.lm_head.weight.T

    @torch.enable_grad()
    def logit_target(self, token, pos=-1):
        """The answer's logit, measured against the average logit."""
        lg = self.logits[pos]
        return lg[token] - lg.mean()

    @torch.enable_grad()
    def attribute(self, target):
        """Direct effect of every leaf on one scalar target: activation x gradient."""
        leaves = [self.emb] + self.errs + self.acts
        grads = torch.autograd.grad(target, leaves, retain_graph=True, allow_unused=True)
        g = [torch.zeros_like(t) if gr is None else gr for t, gr in zip(leaves, grads)]
        emb = (self.emb * g[0]).sum(-1)                                          # (T,)
        err = torch.stack([(e * ge).sum(-1) for e, ge in zip(self.errs, g[1:1 + N_LAYERS])])   # (L, T)
        feat = [a * ga for a, ga in zip(self.acts, g[1 + N_LAYERS:])]            # per layer (n_l,)
        return emb.detach(), err.detach(), [f.detach() for f in feat]


# ---------- 4. walk back from the answer ----------
@dataclass
class Graph:
    tokens: list
    target: str
    nodes: list          # dicts: kind (feature / error / token / logit), layer, pos, feature, act, influence
    edges: list          # (source node index, target node index, weight)


@torch.enable_grad()
def trace(model, tok, text, answer=None, versus=None, per_layer=12, coverage=0.8, log=print):
    """Build the circuit for the model's next word after `text` (or `answer`, if given).

    Walk from the answer back through the layers, top to bottom. At each layer keep the features that
    carry most of the influence on the answer (up to `coverage` of it, at most `per_layer`), and for each
    kept feature one backward pass gives its direct inputs.
    With `versus`, the target is the answer's logit minus that word's logit: why this answer and not that one.
    """
    run = record(model, tok, text)
    feats = [encode(run, l) for l in range(N_LAYERS)]
    R = Replacement(model, run, feats)
    T = len(run.ids)
    token = run.logits[-1].argmax().item() if answer is None else tok.encode(answer)[0]
    other = None if versus is None else tok.encode(versus)[0]
    target = lambda: R.logit_target(token) if other is None else R.logits[-1][token] - R.logits[-1][other]

    infl = [torch.zeros(len(f.act)) for f in feats]      # influence of every active feature on the answer
    infl_err, infl_emb = torch.zeros(N_LAYERS, T), torch.zeros(T)
    direct = {}                                          # (layer, i) or "logit" -> its direct input attributions

    def spread(key, weight):
        emb, err, feat = direct[key] = R.attribute(target() if key == "logit" else R.pre[key[0]][key[1]])
        total = emb.abs().sum() + err.abs().sum() + sum(f.abs().sum() for f in feat)
        if total == 0: return
        infl_emb.add_(weight * emb.abs() / total); infl_err.add_(weight * err.abs() / total)
        for l in range(N_LAYERS): infl[l].add_(weight * feat[l].abs() / total)

    spread("logit", 1.0)
    kept = []
    for l in reversed(range(N_LAYERS)):
        if not len(infl[l]): continue
        order = infl[l].argsort(descending=True)
        share = infl[l][order].cumsum(0) / infl[l].sum().clamp_min(1e-12)
        n = min(per_layer, int((share < coverage).sum()) + 1)
        for i in order[:n].tolist():
            kept.append((l, i)); spread((l, i), infl[l][i].item())
        log(f"layer {l}: kept {n} of {len(infl[l])} active features")

    # nodes: kept features, plus every token and the error terms that matter, plus the answer
    nodes, index = [], {}
    def add(key, **d):
        index[key] = len(nodes); nodes.append(d)
    for l, i in kept:
        f = feats[l]
        add(("f", l, i), kind="feature", layer=l, pos=int(f.pos[i]), feature=int(f.idx[i]), act=float(f.act[i]), influence=float(infl[l][i]))
    for p in range(T):
        add(("t", p), kind="token", layer=-1, pos=p, influence=float(infl_emb[p]))
    for l, p in torch.nonzero(infl_err > 0.01).tolist():
        add(("e", l, p), kind="error", layer=l, pos=p, influence=float(infl_err[l, p]))
    add("logit", kind="logit", layer=N_LAYERS, pos=T - 1, influence=1.0)

    edges = []
    for key, (emb, err, feat) in direct.items():
        tgt = index["logit"] if key == "logit" else index[("f", *key)]
        for p in range(T): edges.append((index[("t", p)], tgt, float(emb[p])))
        for (l, p), j in [((k[1], k[2]), j) for k, j in index.items() if k[0] == "e"]:
            edges.append((j, tgt, float(err[l, p])))
        for l, i in kept:
            w = float(feat[l][i])
            if w: edges.append((index[("f", l, i)], tgt, w))
    return Graph(run.tokens, tok.decode(token), nodes, edges), R, feats


@torch.no_grad()
def says(model, tok, layer, feature, k=6):
    """What a feature writes, read through the unembedding: the words it pushes up."""
    w = decoder_row(layer, feature) * model.model.norm.weight
    top = (w @ model.lm_head.weight.T).topk(k).indices
    return [tok.decode(i) for i in top]


# ---------- 5. naming features: the text that makes them fire ----------
def corpus(n=2000):
    """Wikipedia paragraphs (from the HotpotQA dataset), one per entry."""
    import glob, pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    folder = snapshot_download("hotpotqa/hotpot_qa", repo_type="dataset", allow_patterns=["distractor/validation-*"])
    rows = pq.read_table(glob.glob(f"{folder}/distractor/validation-*.parquet")[0], columns=["context"]).to_pylist()
    seen, out = set(), []
    for r in rows:
        for title, sents in zip(r["context"]["title"], r["context"]["sentences"]):
            if title not in seen:
                seen.add(title); out.append("".join(sents))
                if len(out) == n: return out
    return out


@torch.no_grad()
def top_examples(model, tok, wanted, texts, k=6, max_len=64, batch=32, device="mps"):
    """For each (layer, feature) in `wanted`, the k places in `texts` where it fires hardest."""
    import heapq
    by_layer = {}
    for l, i in wanted: by_layer.setdefault(l, []).append(i)
    enc = {}
    for l, ids in by_layer.items():
        with safe_open(transcoder_path(l), "pt") as f:
            enc[l] = (f.get_tensor("W_enc")[ids].float().to(device), f.get_tensor("b_enc")[ids].float().to(device), ids)
    best = {key: [] for key in wanted}
    model.to(device)
    for b in range(0, len(texts), batch):
        x = tok(texts[b:b + batch], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
        acts = {}
        hooks = [model.model.layers[l].mlp.register_forward_pre_hook(
                 lambda m, a, l=l: acts.__setitem__(l, a[0] @ enc[l][0].T + enc[l][1])) for l in enc]
        model(**x); [h.remove() for h in hooks]
        keep = x.attention_mask.clone(); keep[:, 0] = 0                       # skip padding and the sink token
        for l, a in acts.items():
            a = (a * keep[..., None]).cpu()                                   # (B, T, n)
            for j, feat in enumerate(enc[l][2]):
                v, flat = a[..., j].flatten().topk(k)
                for val, fl in zip(v.tolist(), flat.tolist()):
                    if val <= 0: break
                    item = (val, b + fl // a.shape[1], fl % a.shape[1])
                    h = best[(l, feat)]
                    heapq.heappush(h, item) if len(h) < k else heapq.heappushpop(h, item)
    model.to("cpu")
    out = {}
    for key, h in best.items():
        ex = []
        for val, t, p in sorted(h, reverse=True):
            ids = tok(texts[t], truncation=True, max_length=max_len).input_ids
            before = tok.decode(ids[max(0, p - 10):p]); word = tok.decode(ids[p]); after = tok.decode(ids[p + 1:p + 3])
            ex.append((round(val, 2), f"{before}[[{word}]]{after}".replace("\n", " ")))
        out[key] = ex
    return out


# ---------- 6. checking a circuit: edit features inside the real model ----------
@torch.no_grad()
def run_with_edits(model, tok, text, edits, top=5):
    """Run the REAL model (attention not frozen), changing some features' activations on the way.
    edits: list of (layer, pos, feature, delta). Each adds delta x the feature's decoder vector to that layer's
    MLP output at that word; delta = -activation switches the feature off."""
    ids = tok(text, return_tensors="pt").input_ids
    by_layer = {}
    for l, p, i, d in edits: by_layer.setdefault(l, []).append((p, d * decoder_row(l, i)))
    def hook(l):
        def f(m, a, out):
            out = out.clone()
            for p, v in by_layer[l]: out[0, p] += v
            return out
        return f
    hs = [model.model.layers[l].mlp.register_forward_hook(hook(l)) for l in by_layer]
    try:
        probs = model(ids).logits[0, -1].softmax(-1)
    finally:
        for h in hs: h.remove()
    v, i = probs.topk(top)
    return [(tok.decode(t), round(float(p), 3)) for p, t in zip(v, i)], probs
