#!/usr/bin/env python
"""
ergoq: layer-by-layer EXL3 quantization of Amazon Ergo (BF16 checkpoint -> trellis-coded pack).

The forward is the transformers reference (ErgoDecoderLayer and its router, masks and rotary tables, run one
layer at a time); the quantizer is exllamav3's (quantize_exl3 / quantize_exl3_batch, mul1 codebook), called
as a library with Hessians captured here.

Two streams of calibration states are carried through the layers:
  ref  the BF16 model's states (never quantized), for error figures only
  q    the states of the pack as quantized so far; every Hessian is captured on this stream

Per layer: the reference forward; attention Hessians and attention quantized; the MoE inputs captured behind
the quantized attention; shared expert up then down (down on the quantized up's activations); each routed
expert's up against its own routing-weighted Hessian, then its down on the quantized up's activations; the
quantized layer's forward advances the q stream. Each expert Hessian follows exllamav3's --moe_affinity_eps
form: the tokens the router sends to the expert, weighted by their routing weight, plus eps times the whole
input distribution.

Output: one safetensors file per layer (EXL3 quadruples trellis/suh/svh/mul1 per matrix, native tensors
copied), plus top.safetensors (embedding, final norm, head).
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

DEV = torch.device("cuda:0")
BF16 = torch.bfloat16


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class Timer:
    def __init__(self):
        self.t = {}

    def add(self, name, dt):
        self.t[name] = self.t.get(name, 0.0) + dt

    class _Ctx:
        def __init__(self, owner, name):
            self.o, self.n = owner, name

        def __enter__(self):
            torch.cuda.synchronize()
            self.t0 = time.time()

        def __exit__(self, *exc):
            torch.cuda.synchronize()
            self.o.add(self.n, time.time() - self.t0)

    def __call__(self, name):
        return Timer._Ctx(self, name)


# ----------------------------------------------------------------------------------------------- checkpoint

class Checkpoint:
    def __init__(self, model_dir):
        self.dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.wmap = json.load(f)["weight_map"]

    def keys(self, prefix):
        return [k for k in self.wmap if k.startswith(prefix)]

    def load(self, keys, device=DEV):
        by_file = {}
        for k in keys:
            by_file.setdefault(self.wmap[k], []).append(k)
        out = {}
        for fn, ks in by_file.items():
            with safe_open(os.path.join(self.dir, fn), framework="pt", device=str(device)) as f:
                for k in ks:
                    out[k] = f.get_tensor(k)
        return out


def layer_state_dict(idx, T, sparse):
    """transformers' conversion mapping for one layer (conversion_mapping.py, "ergo")"""
    p = f"layers.{idx}."
    sd = {
        "input_layernorm.weight": T[p + "attention_norm.weight"],
        "post_attention_layernorm.weight": T[p + "post_attention_norm.weight"],
        "pre_feedforward_layernorm.weight": T[p + "ffn_norm.weight"],
        "post_feedforward_layernorm.weight": T[p + "post_ffn_norm.weight"],
        "attention_residual_gate.weight": T[p + "post_attention_residual.scale"],
        "feedforward_residual_gate.weight": T[p + "post_ffn_residual.scale"],
        "self_attn.qkv_proj.weight": T[p + "attention.wqkv.weight"],
        "self_attn.o_proj.weight": T[p + "attention.wo.weight"],
        "self_attn.q_norm.weight": T[p + "attention.q_norm.weight"],
        "self_attn.k_norm.weight": T[p + "attention.k_norm.weight"],
    }
    if sparse:
        sd.update({
            "mlp.gate.linear.weight": T[p + "feed_forward.gate_kernel"].T.contiguous().float(),
            "mlp.gate.e_score_correction_bias": T[p + "feed_forward.router_bias"],
            "mlp.experts.up_proj": T[p + "feed_forward.up_proj"],
            "mlp.experts.down_proj": T[p + "feed_forward.down_proj"],
            "mlp.experts.post_expert_norm.weight": T[p + "feed_forward.expert_output_norm.scale"],
            "mlp.shared_experts.up_proj.weight": T[p + "feed_forward.shared_up_proj"].T.contiguous(),
            "mlp.shared_experts.down_proj.weight": T[p + "feed_forward.shared_down_proj"].T.contiguous(),
            "mlp.shared_experts.norm.weight": T[p + "feed_forward.shared_expert_output_norm.scale"],
        })
    else:
        sd.update({
            "mlp.up_proj.weight": T[p + "feed_forward.up.weight"],
            "mlp.down_proj.weight": T[p + "feed_forward.down.weight"],
        })
    return sd


def build_layer(config, idx, T):
    from transformers.models.ergo.modeling_ergo import ErgoDecoderLayer
    sparse = config.mlp_layer_types[idx] != "dense"
    with torch.device("meta"):
        layer = ErgoDecoderLayer(config, idx)
    missing = layer.load_state_dict(layer_state_dict(idx, T, sparse), strict=True, assign=True)
    assert not missing.missing_keys and not missing.unexpected_keys, missing
    layer.eval()
    return layer, sparse


# ------------------------------------------------------------------------------------------------- forward

class Ctx:
    """Masks and rotary tables for a batch shape, built the way ErgoModel.forward builds them"""

    def __init__(self, config):
        from transformers.models.ergo.modeling_ergo import ErgoRotaryEmbedding
        self.config = config
        self.rot = ErgoRotaryEmbedding(config).to(DEV)
        self.cache = {}

    def get(self, B, T):
        if (B, T) not in self.cache:
            from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
            dummy = torch.zeros(B, T, 1, dtype=torch.float32, device=DEV)
            pos = torch.arange(T, device=DEV).unsqueeze(0)
            kw = dict(config=self.config, inputs_embeds=dummy, attention_mask=None, cache=None, position_ids=pos)
            masks = {"full_attention": create_causal_mask(**kw),
                     "sliding_attention": create_sliding_window_causal_mask(**kw)}
            pe = {lt: self.rot(dummy, pos, lt) for lt in self.rot.rope_type}
            self.cache = {(B, T): (masks, pe, pos)}
        return self.cache[(B, T)]


def attn_half(layer, ctx, lt, h):
    """ErgoDecoderLayer.forward, first half: h (fp32 [B, T, H]) -> the stream after the attention gate"""
    masks, pe, pos = ctx.get(h.shape[0], h.shape[1])
    branch = layer.self_attn.o_proj.weight.dtype
    x = layer.input_layernorm(h).to(branch)
    x, _ = layer.self_attn(hidden_states=x, position_embeddings=pe.get(lt), attention_mask=masks[lt],
                           cache=None, position_ids=pos)
    x = layer.post_attention_layernorm(x.float())
    return layer.attention_residual_gate(x, h)


def routed_forward(xf, up, down, scale, eps, idx, w):
    """ErgoExperts.forward for flat rows: each route through its expert, RMS-normalized with the expert's own
    scale, rounded to the branch dtype, then the weighted sum over routes"""
    N, H = xf.shape
    acc = torch.zeros(N, H, dtype=torch.float32, device=xf.device)
    k = idx.shape[1]
    flat_e = idx.reshape(-1)
    tok = torch.arange(N, device=xf.device).repeat_interleave(k)
    order = torch.argsort(flat_e, stable=True)
    es, counts = torch.unique_consecutive(flat_e[order], return_counts=True)
    tok_s, w_s = tok[order], w.reshape(-1)[order]
    start = 0
    for e, c in zip(es.tolist(), counts.tolist()):
        rows, ww = tok_s[start:start + c], w_s[start:start + c]
        a = F.relu(xf[rows] @ up[e])
        y = ((a * a) @ down[e]).float()
        y = F.rms_norm(y, (H,), eps=eps) * scale[e]
        acc.index_add_(0, rows, y.to(xf.dtype).float() * ww.unsqueeze(1))
        start += c
    return acc.to(xf.dtype)


def moe_forward(mlp, x):
    """ErgoMoE.forward"""
    shape = x.shape
    xf = x.reshape(-1, shape[-1])
    _, w, idx = mlp.gate(xf)
    ex = mlp.experts
    out = routed_forward(xf, ex.up_proj, ex.down_proj, ex.post_expert_norm.weight, ex.post_expert_norm.eps, idx, w)
    return out.view(shape) + mlp.shared_experts(x)


def ffn_half(layer, sparse, h):
    branch = layer.self_attn.o_proj.weight.dtype
    x = layer.pre_feedforward_layernorm(h).to(branch)
    x = moe_forward(layer.mlp, x) if sparse else layer.mlp(x)
    x = layer.post_feedforward_layernorm(x.float())
    return layer.feedforward_residual_gate(x, h)


def relu2(x):
    x = F.relu(x)
    return x * x


# ------------------------------------------------------------------------------------------------ Hessians

class HAcc:
    def __init__(self, n):
        self.H = torch.zeros(n, n, dtype=torch.float32, device=DEV)
        self.count = 0

    def add(self, x, chunk=32768):
        x = x.reshape(-1, x.shape[-1])
        for i in range(0, x.shape[0], chunk):
            xc = x[i:i + chunk].float()
            self.H.addmm_(xc.T, xc)
        self.count += x.shape[0]


def hdata(H, count, key):
    return {"H": H, "count": count, "finalized": False, "num_total": 0, "first_key": key,
            "inf_nan": torch.zeros(2, dtype=torch.long, device=DEV), "device": DEV}


# ----------------------------------------------------------------------------------------------- quantizer

class Quant:
    def __init__(self, work_dir):
        from exllamav3.modules.quant.exl3_lib import quantize as q
        from exllamav3.modules.quant.exl3 import LinearEXL3
        q.NO_SWAP = True
        self.q = q
        self.LinearEXL3 = LinearEXL3
        self.debug_dir = os.path.join(work_dir, "debug")

    def args(self, K, key, seed):
        return {"seed": seed, "K": K, "devices": [DEV], "device_ratios": None, "apply_out_scales": None,
                "debug_dir": self.debug_dir, "key": key, "mul1": True, "scaled_hessian": True}

    def one(self, weight_in_out, H, count, K, key, seed):
        """weight (in, out) in any dtype -> (out_tensors, proxy_err)"""
        _, perr, ot = self.q.quantize_exl3(weight_in_out.float().clone(), hdata(H, count, key),
                                           self.args(K, key, seed), False)
        return ot, perr

    def batch(self, weights, Hs, counts, K, keys, seed):
        res = self.q.quantize_exl3_batch([w for w in weights],
                                         [hdata(H, c, k) for H, c, k in zip(Hs, counts, keys)],
                                         [self.args(K, k, seed) for k in keys])
        return [r[1] for r in res], [r[0] for r in res]

    def recon(self, ot, k, n):
        """The weight the pack decodes to, (in, out) fp16"""
        lin = self.LinearEXL3(None, k, n, suh=ot["suh"], svh=ot["svh"], trellis=ot["trellis"],
                              mul1=ot.get("mul1"), mcg=ot.get("mcg"), out_dtype=torch.half)
        return lin.get_weight_tensor()


def install_pack(layer, sparse, idx, path, Q, H):
    """Replace a layer's quantized matrices by what its pack file decodes to (replay of a finished layer)"""
    p = f"layers.{idx}."
    with safe_open(path, framework="pt", device=str(DEV)) as f:
        def ot(name):
            return {s: f.get_tensor(f"{name}.{s}") for s in ("trellis", "suh", "svh", "mul1")}

        def lin(name, mod):
            w = mod.weight.data
            mod.weight.data = Q.recon(ot(p + name), w.shape[1], w.shape[0]).T.contiguous().to(w.dtype)

        lin("attention.wqkv", layer.self_attn.qkv_proj)
        lin("attention.wo", layer.self_attn.o_proj)
        if not sparse:
            lin("feed_forward.up", layer.mlp.up_proj)
            lin("feed_forward.down", layer.mlp.down_proj)
        else:
            lin("feed_forward.shared_up_proj", layer.mlp.shared_experts.up_proj)
            lin("feed_forward.shared_down_proj", layer.mlp.shared_experts.down_proj)
            ex = layer.mlp.experts
            for e in range(ex.up_proj.shape[0]):
                ex.up_proj.data[e] = Q.recon(ot(f"{p}feed_forward.up_proj.{e}"), H, ex.up_proj.shape[2]).to(ex.up_proj.dtype)
                ex.down_proj.data[e] = Q.recon(ot(f"{p}feed_forward.down_proj.{e}"), ex.down_proj.shape[1], H).to(ex.down_proj.dtype)


def rel_rms(a, b):
    """||a - b|| / ||b||"""
    a, b = a.float(), b.float()
    return ((a - b).square().sum() / b.square().sum()).sqrt().item()


def tok_err(a, b, chunk=16):
    """Per-token relative error |a_t - b_t| / |b_t| over [rows, tokens, H] states: (median, mean, 99th percentile)
    over tokens. A pooled figure (error power over stream power) is dominated by the ~1 % of tokens with very
    large norms; every consumer of the stream normalizes per token, so tokens count equally here"""
    r = []
    for i in range(0, a.shape[0], chunk):
        x, y = a[i:i + chunk].double(), b[i:i + chunk].to(a.device).double()
        r.append(((x - y).square().sum(-1) / y.square().sum(-1)).sqrt().flatten())
    r = torch.cat(r).float()
    srt = r.sort().values
    return r.median().item(), r.mean().item(), srt[int(0.99 * (srt.numel() - 1))].item()


def put(pack, name, ot):
    for k, v in ot.items():
        pack[f"{name}.{k}"] = v.detach().cpu().contiguous()


# --------------------------------------------------------------------------------------------- calibration

class TokAdapter:
    """What exllamav3's calibration_data functions use of its tokenizer"""

    def __init__(self, tok, vocab):
        self.tok, self.actual_vocab_size = tok, vocab
        self.bos, self.eos = tok.bos_token_id, tok.eos_token_id

    def encode(self, text, add_bos=False, add_eos=False):
        ids = self.tok.encode(text, add_special_tokens=False)
        if add_bos and self.bos is not None:
            ids = [self.bos] + ids
        if add_eos and self.eos is not None:
            ids = ids + [self.eos]
        return torch.tensor([ids], dtype=torch.long)


CHAT_ASKS = ["Refactor this so it is easier to test:", "Why does this fail? Find the bug and fix it.",
             "Add error handling to the following code.", "Explain what this does, then write unit tests for it.",
             "Port this to Python and keep the behaviour identical.", "Review this change and point out any problems.",
             "Implement the function described below.", "Summarize the following for a new team member.",
             "Speed this up without changing its results.", "Write documentation for the following."]
CHAT_TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command and return its output.",
                                      "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the workspace.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write text to a file.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
]
CHAT_CMDS = ["pytest -q", "git status --short", "ls -la src", "python -m compileall .", "grep -rn TODO src | head",
             "cargo check 2>&1 | tail -20", "npm run lint", "git diff --stat", "wc -l src/*.py"]


def chat_rows(tok, n, cols, cal_dir, seed=7):
    """Rows in the model's own chat format (system / user / assistant with a reasoning block / tool calls and
    results), filled with slices of the bundled code, technical and wiki text. The standard mix is raw text; the
    model is only ever served in this format, so a share of the rows carries its turn structure and control tokens"""
    import random
    rnd = random.Random(seed)
    src = {k: open(os.path.join(cal_dir, k + ".utf8"), encoding="utf8").read() for k in ("code", "technical", "wiki")}

    def chunk(kind, lo, hi):
        text = src[kind]
        m = rnd.randint(lo, hi)
        a = text.find("\n", rnd.randint(0, len(text) - m - 2)) + 1
        return text[a:a + m].strip("\n")

    # Chat rows carry no BOS: the model's tokenizer adds none (add_bos_token false) and its template emits none,
    # so a served prompt starts at the first turn label
    out = []
    while len(out) < n:
        use_tools = rnd.random() < 0.6
        msgs = [{"role": "system", "content": chunk("technical", 150, 500)}] if rnd.random() < 0.5 else []
        while True:
            msgs.append({"role": "user", "content": rnd.choice(CHAT_ASKS) + "\n\n" +
                         chunk("code" if rnd.random() < 0.7 else "technical", 300, 1200)})
            if use_tools and rnd.random() < 0.6:
                name = rnd.choice(["bash", "read_file", "write_file"])
                if name == "bash":
                    arg = {"command": rnd.choice(CHAT_CMDS)}
                elif name == "read_file":
                    arg = {"path": "src/" + rnd.choice(["main.py", "lib.rs", "index.ts", "util.c"])}
                else:
                    arg = {"path": "src/out.py", "content": chunk("code", 100, 400)}
                msgs.append({"role": "assistant", "reasoning_content": chunk(rnd.choice(["technical", "wiki"]), 150, 600),
                             "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arg}}]})
                msgs.append({"role": "tool", "content": chunk("technical" if name == "bash" else "code", 100, 600)})
            msgs.append({"role": "assistant", "reasoning_content": chunk(rnd.choice(["technical", "wiki"]), 200, 900),
                         "content": chunk("code" if rnd.random() < 0.7 else "technical", 300, 1500)})
            ids = tok.apply_chat_template(msgs, tools=CHAT_TOOLS if use_tools else None, tokenize=True,
                                          add_generation_prompt=False)
            ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
            if len(ids) >= cols:
                break
        out.append(ids[:cols])
    return torch.tensor(out, dtype=torch.long)


SYSTEMS = [None, None, "You are a helpful assistant.",
           "You are a senior software engineer. Be precise and keep answers short.",
           "Answer the user's questions. Show your work for calculations.",
           "You are an expert programmer. Reply with code and a brief explanation."]


def natural_chat_rows(tok, n, cols, data_dir, held=False, seed=11):
    """Rows in the chat format built from public instruction data: GSM8K (the worked solution as the reasoning
    block, the final answer as the reply), CodeAlpaca (coding tasks) and Dolly (general instructions), several
    exchanges a row. held=True draws from every tenth item of each set, which calibration never uses"""
    import random
    import re
    rnd = random.Random(seed + (1000 if held else 0))

    def pool(items):
        items = [x for i, x in enumerate(items) if (i % 10 == 0) == held]
        rnd.shuffle(items)
        return iter(items)

    it = {"qa": pool([json.loads(l) for l in open(os.path.join(data_dir, "databricks-dolly-15k.jsonl"), encoding="utf8")]),
          "code": pool(json.load(open(os.path.join(data_dir, "code_alpaca_20k.json"), encoding="utf8"))),
          "math": pool([json.loads(l) for l in open(os.path.join(data_dir, "gsm8k_train.jsonl"), encoding="utf8")])}

    def exchange(kind):
        x = next(it[kind])
        if kind == "math":
            steps, _, final = x["answer"].partition("####")
            return x["question"], re.sub(r"<<[^>]*>>", "", steps).strip(), f"The answer is {final.strip()}."
        if kind == "code":
            return x["instruction"] + ("\n\n" + x["input"] if x.get("input") else ""), "", x["output"]
        return x["instruction"] + ("\n\n" + x["context"] if x.get("context") else ""), "", x["response"]

    out = []
    while len(out) < n:
        kind = ("math", "code", "qa")[len(out) % 3]
        sysm = rnd.choice(SYSTEMS)
        msgs = [{"role": "system", "content": sysm}] if sysm else []
        while True:
            q, r, a = exchange(kind if rnd.random() < 0.8 else rnd.choice(("math", "code", "qa")))
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "reasoning_content": r, "content": a})
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
            ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
            if len(ids) >= cols:
                break
        out.append(ids[:cols])
    return torch.tensor(out, dtype=torch.long)


def n_random_rows(std):
    """Trailing random-token rows of exllamav3's standard mix of `std` rows"""
    return std - sum(max(1, int(w / 135 * std)) for w in (20, 20, 10, 10, 50, 5))


def calibration_rows(model_dir, rows, cols, vocab, chat=0, natural=0, data_dir="/workspace/chat_data"):
    """`chat` synthetic chat-format rows (tool calls), `natural` chat-format rows from instruction data, then
    exllamav3's standard mix (its last rows are random tokens)"""
    from transformers import AutoTokenizer
    from exllamav3.conversion import calibration_data as cd
    tok = AutoTokenizer.from_pretrained(model_dir)
    std = rows - chat - natural
    data = cd.get_default_calibration({"cal_rows": std, "cal_cols": cols}, TokAdapter(tok, vocab))
    assert len(data) == std and all(r.shape[-1] == cols for r in data), "calibration corpus too short for this many rows"
    ids = torch.cat(data, dim=0)
    if natural:
        ids = torch.cat([natural_chat_rows(tok, natural, cols, data_dir), ids], dim=0)
    if chat:
        cal_dir = os.path.join(os.path.dirname(os.path.abspath(cd.__file__)), "standard_cal_data")
        ids = torch.cat([chat_rows(tok, chat, cols, cal_dir), ids], dim=0)
    return ids


# -------------------------------------------------------------------------------------------- layer pass

def run_layer(args, config, ck, ctx, Q, idx, ref, qs, recipe, tm):
    """ref (host memory) and qs (device): fp32 [R, T, H], updated in place to this layer's outputs.
    Returns (pack, report)"""
    R, Tn, H = qs.shape
    bs = args.batch_rows
    lt = config.layer_types[idx]
    p = f"layers.{idx}."
    rep = {"layer": idx, "type": lt, "bits": {}, "proxy": {}}
    pack = {}

    with tm("load"):
        T = ck.load(ck.keys(p))
        layer, sparse = build_layer(config, idx, T)

    # Native tensors go into the pack as they are in the checkpoint
    quantized = {"attention.wqkv.weight", "attention.wo.weight", "feed_forward.up_proj", "feed_forward.down_proj",
                 "feed_forward.shared_up_proj", "feed_forward.shared_down_proj", "feed_forward.up.weight",
                 "feed_forward.down.weight"}
    for k, v in T.items():
        if k[len(p):] not in quantized:
            pack[k] = v.detach().cpu().contiguous()

    # 1. Reference forward
    with tm("ref_forward"):
        for b in range(0, R, bs):
            ref[b:b + bs] = ffn_half(layer, sparse, attn_half(layer, ctx, lt, ref[b:b + bs].to(DEV))).cpu()

    # 2. Attention: Hessians on the q stream, quantize, install
    att = layer.self_attn
    h_qkv, h_o = HAcc(H), HAcc(att.o_proj.in_features)
    hooks = [att.qkv_proj.register_forward_pre_hook(lambda m, a: h_qkv.add(a[0])),
             att.o_proj.register_forward_pre_hook(lambda m, a: h_o.add(a[0]))]
    with tm("attn_capture"):
        for b in range(0, R, bs):
            attn_half(layer, ctx, lt, qs[b:b + bs])
    for hk in hooks:
        hk.remove()
    Kd = recipe["dense_bits"]                          # one width, or a list with a width for every layer
    if isinstance(Kd, list):
        Kd = Kd[idx]
    with tm("attn_quant"):
        for name, lin, acc in (("attention.wqkv", att.qkv_proj, h_qkv), ("attention.wo", att.o_proj, h_o)):
            w = lin.weight.data
            ot, perr = Q.one(w.T.contiguous(), acc.H, acc.count, Kd, p + name, idx)
            wq = Q.recon(ot, w.shape[1], w.shape[0])
            rep["proxy"][name] = perr
            rep.setdefault("werr", {})[name] = rel_rms(wq.T, w)
            lin.weight.data = wq.T.contiguous().to(w.dtype)
            put(pack, p + name, ot)
            rep["bits"][name] = Kd
    del h_qkv, h_o

    # 3. The stream behind the quantized attention
    with tm("attn_forward"):
        for b in range(0, R, bs):
            qs[b:b + bs] = attn_half(layer, ctx, lt, qs[b:b + bs])

    branch = att.o_proj.weight.dtype
    if not sparse:
        # Leading dense layer: up, then down on the quantized up's activations
        mlp = layer.mlp
        h_up = HAcc(H)
        X = []
        with tm("mlp_capture"):
            for b in range(0, R, bs):
                x = layer.pre_feedforward_layernorm(qs[b:b + bs]).to(branch).reshape(-1, H)
                h_up.add(x)
                X.append(x)
        with tm("dense_quant"):
            w = mlp.up_proj.weight.data
            ot, perr = Q.one(w.T.contiguous(), h_up.H, h_up.count, Kd, p + "feed_forward.up", idx)
            wq = Q.recon(ot, w.shape[1], w.shape[0])
            rep["proxy"]["feed_forward.up"] = perr
            rep.setdefault("werr", {})["feed_forward.up"] = rel_rms(wq.T, w)
            mlp.up_proj.weight.data = wq.T.contiguous().to(w.dtype)
            put(pack, p + "feed_forward.up", ot)
            del h_up, w, wq
            h_dn = HAcc(mlp.down_proj.in_features)
            for x in X:
                for i in range(0, x.shape[0], 8192):
                    h_dn.add(relu2(mlp.up_proj(x[i:i + 8192])))
            w = mlp.down_proj.weight.data
            ot, perr = Q.one(w.T.contiguous(), h_dn.H, h_dn.count, Kd, p + "feed_forward.down", idx)
            wq = Q.recon(ot, w.shape[1], w.shape[0])
            rep["proxy"]["feed_forward.down"] = perr
            rep["werr"]["feed_forward.down"] = rel_rms(wq.T, w)
            mlp.down_proj.weight.data = wq.T.contiguous().to(w.dtype)
            put(pack, p + "feed_forward.down", ot)
            rep["bits"]["feed_forward"] = Kd
            del h_dn, w, wq, X
    else:
        mlp = layer.mlp
        ex = mlp.experts
        E = ex.up_proj.shape[0]
        # 4. MoE inputs and routing on the q stream
        h_x = HAcc(H)
        X, IDX, W = [], [], []
        with tm("mlp_capture"):
            for b in range(0, R, bs):
                x = layer.pre_feedforward_layernorm(qs[b:b + bs]).to(branch).reshape(-1, H)
                _, w_, i_ = mlp.gate(x)
                h_x.add(x)
                X.append(x)
                IDX.append(i_)
                W.append(w_)
        X, IDX, W = torch.cat(X), torch.cat(IDX), torch.cat(W)
        N = X.shape[0]
        Hs = h_x.H / N

        # 5. Shared expert
        sh = mlp.shared_experts
        with tm("shared_quant"):
            w = sh.up_proj.weight.data
            ot, perr = Q.one(w.T.contiguous(), h_x.H.clone(), N, Kd, p + "feed_forward.shared_up_proj", idx)
            wq = Q.recon(ot, w.shape[1], w.shape[0])
            rep["proxy"]["shared_up"] = perr
            rep.setdefault("werr", {})["shared_up"] = rel_rms(wq.T, w)
            sh.up_proj.weight.data = wq.T.contiguous().to(w.dtype)
            put(pack, p + "feed_forward.shared_up_proj", ot)
            h_sd = HAcc(sh.down_proj.in_features)
            for i in range(0, N, 32768):
                h_sd.add(relu2(sh.up_proj(X[i:i + 32768])))
            w = sh.down_proj.weight.data
            ot, perr = Q.one(w.T.contiguous(), h_sd.H, h_sd.count, Kd, p + "feed_forward.shared_down_proj", idx)
            wq = Q.recon(ot, w.shape[1], w.shape[0])
            rep["proxy"]["shared_down"] = perr
            rep["werr"]["shared_down"] = rel_rms(wq.T, w)
            sh.down_proj.weight.data = wq.T.contiguous().to(w.dtype)
            put(pack, p + "feed_forward.shared_down_proj", ot)
            rep["bits"]["shared"] = Kd
            del h_sd, w, wq
        del h_x

        # 6. Routed experts
        eps = args.affinity_eps
        k = IDX.shape[1]
        flat_e = IDX.reshape(-1)
        tok = torch.arange(N, device=DEV).repeat_interleave(k)
        order = torch.argsort(flat_e, stable=True)
        counts = torch.bincount(flat_e, minlength=E)
        starts = torch.cumsum(counts, 0) - counts
        tok_s, w_s = tok[order], W.reshape(-1)[order]
        p_mean = torch.zeros(E, dtype=torch.float64, device=DEV).index_add_(0, flat_e, W.reshape(-1).double()) / N
        g = torch.Generator(device="cpu").manual_seed(1234 + idx)
        plain = torch.randperm(N, generator=g)[:min(N, args.plain_rows)].to(DEV).sort().values
        Xp = X[plain]
        K_up, K_dn = recipe["up_bits"][idx], recipe["down_bits"][idx]
        rep["bits"].update({"up": K_up, "down": K_dn})
        rep["routed_min"], rep["routed_max"] = int(counts.min()), int(counts.max())
        e_list = list(range(E)) if args.experts is None else list(range(min(E, args.experts)))
        up_err, dn_err, up_px, dn_px = [], [], [], []
        EB = args.expert_batch

        def routed(e):
            s, c = int(starts[e]), int(counts[e])
            return tok_s[s:s + c], w_s[s:s + c].float()

        for b0 in range(0, len(e_list), EB):
            eb = e_list[b0:b0 + EB]
            with tm("up_hess"):
                Hl = []
                for e in eb:
                    rows, ww = routed(e)
                    B = torch.zeros(H, H, dtype=torch.float32, device=DEV)
                    for i in range(0, rows.numel(), 32768):
                        xc = X[rows[i:i + 32768]].float()
                        B.addmm_((xc * ww[i:i + 32768].unsqueeze(1)).T, xc)
                    Hl.append(B.div_(N).add_(Hs, alpha=eps * p_mean[e].item()))
            with tm("up_quant"):
                ots, perrs = Q.batch([ex.up_proj.data[e] for e in eb], Hl, [1] * len(eb), K_up,
                                     [f"{p}feed_forward.up_proj.{e}" for e in eb], idx)
            del Hl
            with tm("up_install"):
                for e, ot, perr in zip(eb, ots, perrs):
                    wq = Q.recon(ot, H, ex.up_proj.shape[2])
                    up_err.append(rel_rms(wq, ex.up_proj.data[e]))
                    up_px.append(perr)
                    ex.up_proj.data[e] = wq.to(ex.up_proj.dtype)
                    put(pack, f"{p}feed_forward.up_proj.{e}", ot)
            with tm("down_hess"):
                Hl, cl = [], []
                for e in eb:
                    rows, ww = routed(e)
                    up_e = ex.up_proj.data[e]
                    Ha = torch.zeros(up_e.shape[1], up_e.shape[1], dtype=torch.float32, device=DEV)
                    for i in range(0, rows.numel(), 32768):
                        a = relu2(X[rows[i:i + 32768]] @ up_e).float()
                        Ha.addmm_((a * ww[i:i + 32768].unsqueeze(1)).T, a)
                    a = relu2(Xp @ up_e).float()
                    Hp = a.T @ a
                    s = ww.sum().item()
                    Hl.append(Hp.mul_(eps * s / Xp.shape[0]).add_(Ha))
                    cl.append((1.0 + eps) * s)
            with tm("down_quant"):
                ots, perrs = Q.batch([ex.down_proj.data[e] for e in eb], Hl, cl, K_dn,
                                     [f"{p}feed_forward.down_proj.{e}" for e in eb], idx)
            del Hl
            with tm("down_install"):
                for e, ot, perr in zip(eb, ots, perrs):
                    wq = Q.recon(ot, ex.down_proj.shape[1], H)
                    dn_err.append(rel_rms(wq, ex.down_proj.data[e]))
                    dn_px.append(perr)
                    ex.down_proj.data[e] = wq.to(ex.down_proj.dtype)
                    put(pack, f"{p}feed_forward.down_proj.{e}", ot)
            if args.verbose or b0 == 0:
                log(f"   layer {idx} experts {eb[0]}..{eb[-1]}: up werr {sum(up_err[-len(eb):]) / len(eb):.4f} "
                    f"down werr {sum(dn_err[-len(eb):]) / len(eb):.4f}  " +
                    " ".join(f"{n} {tm.t.get(n, 0):.0f}s" for n in ("up_hess", "up_quant", "down_hess", "down_quant")))
        mean = lambda v: sum(v) / max(len(v), 1)
        rep["werr"].update({"up": mean(up_err), "down": mean(dn_err)})
        rep["proxy"].update({"up": mean([x for x in up_px if x is not None]),
                             "down": mean([x for x in dn_px if x is not None])})
        rep["experts_done"] = len(e_list)
        del X, IDX, W, Xp, Hs

    # 7. The quantized layer's second half advances the q stream
    with tm("q_forward"):
        for b in range(0, R, bs):
            qs[b:b + bs] = ffn_half(layer, sparse, qs[b:b + bs])
    n_txt = args.text_rows
    rep["stream_err"], rep["stream_err_mean"], rep["stream_err_p99"] = tok_err(qs[:n_txt], ref[:n_txt])
    del layer, T
    torch.cuda.empty_cache()
    return pack, rep


# ---------------------------------------------------------------------------------------------------- main

def default_recipe(n_layers, base=3, dense=6):
    return {"dense_bits": dense, "head_bits": dense, "up_bits": [base] * n_layers, "down_bits": [base] * n_layers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/models/Ergo-bf16")
    ap.add_argument("--out", default="/workspace/out/Ergo-exl3")
    ap.add_argument("--work", default="/workspace/work")
    ap.add_argument("--recipe", default=None, help="JSON: dense_bits (one width or one a layer), head_bits, up_bits[layer], down_bits[layer]")
    ap.add_argument("--rows", type=int, default=250)
    ap.add_argument("--chat-rows", type=int, default=0, help="rows of --rows: synthetic chat-format rows with tool calls")
    ap.add_argument("--natural-rows", type=int, default=0, help="rows of --rows: chat-format rows from instruction data")
    ap.add_argument("--chat-data", default="/workspace/chat_data")
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--batch-rows", type=int, default=8)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--replay", type=int, default=0, help="rebuild the states at this layer from existing layer files, then continue")
    ap.add_argument("--last", type=int, default=None, help="last layer to process (inclusive)")
    ap.add_argument("--experts", type=int, default=None, help="pilot: quantize only the first N experts of a layer")
    ap.add_argument("--expert-batch", type=int, default=16)
    ap.add_argument("--affinity-eps", type=float, default=0.01)
    ap.add_argument("--plain-rows", type=int, default=65536)
    ap.add_argument("--base-bits", type=int, default=3)
    ap.add_argument("--state-every", type=int, default=4)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    from transformers import AutoConfig
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    config = AutoConfig.from_pretrained(args.model)
    config._attn_implementation = "sdpa"
    L = config.num_hidden_layers
    recipe = json.load(open(args.recipe)) if args.recipe else default_recipe(L, args.base_bits)
    ck = Checkpoint(args.model)
    Q = Quant(args.work)
    ctx = Ctx(config)
    tm_all = Timer()

    state_path = os.path.join(args.work, "state.pt")
    prog_path = os.path.join(args.work, "progress.json")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"next": 0, "reports": []}
    with torch.inference_mode():
        if prog["next"] > 0 and os.path.exists(state_path):
            st = torch.load(state_path, map_location="cpu")
            assert st["next"] == prog["next"], "state and progress disagree"
            ref, qs, ids = st["ref"].float(), st["qs"].float().to(DEV), st["ids"]
            log(f"resumed at layer {prog['next']}")
        else:
            with tm_all("calibration"):
                ids = calibration_rows(args.model, args.rows, args.cols, config.vocab_size, args.chat_rows,
                                       args.natural_rows, args.chat_data)
            emb = ck.load(["tok_embeddings.weight"])["tok_embeddings.weight"]
            qs = emb[ids.to(DEV)].float()
            ref = qs.cpu()
            del emb
            prog = {"next": 0, "reports": []}
            log(f"calibration: {tuple(ids.shape)} rows x tokens, states {ref.shape}, {ref.numel() * 4 / 2**30:.1f} GiB a stream")
        # the stream error is reported over the rows before the trailing random-token rows
        args.text_rows = ids.shape[0] - n_random_rows(ids.shape[0] - args.chat_rows - args.natural_rows)
        prog["cal"] = {"rows": int(ids.shape[0]), "cols": int(ids.shape[1]), "chat": args.chat_rows,
                       "natural": args.natural_rows, "text_rows": int(args.text_rows)}
        if args.replay and prog["next"] == 0:
            # Rebuild both streams at layer `replay` from the layer files already written, without requantizing
            for idx in range(args.replay):
                path = os.path.join(args.out, f"layer-{idx:03d}.safetensors")
                assert os.path.exists(path), f"replay needs {path}"
                T = ck.load(ck.keys(f"layers.{idx}."))
                layer, sparse = build_layer(config, idx, T)
                lt = config.layer_types[idx]
                for b in range(0, ref.shape[0], args.batch_rows):
                    ref[b:b + args.batch_rows] = ffn_half(layer, sparse, attn_half(layer, ctx, lt, ref[b:b + args.batch_rows].to(DEV))).cpu()
                install_pack(layer, sparse, idx, path, Q, config.hidden_size)
                for b in range(0, qs.shape[0], args.batch_rows):
                    qs[b:b + args.batch_rows] = ffn_half(layer, sparse, attn_half(layer, ctx, lt, qs[b:b + args.batch_rows]))
                rp = os.path.join(args.work, f"report-{idx:03d}.json")
                prog["reports"].append(json.load(open(rp)) if os.path.exists(rp) else {"layer": idx, "replayed": True})
                log(f"replayed layer {idx}: per-token stream err median {tok_err(qs[:args.text_rows], ref[:args.text_rows])[0]:.4f}")
                del layer, T
                torch.cuda.empty_cache()
            prog["next"] = args.replay
        first = max(args.first, prog["next"])
        last = L - 1 if args.last is None else args.last
        for idx in range(first, last + 1):
            tm = Timer()
            t0 = time.time()
            if args.recipe:
                # re-read at every layer: later layers' bits can be changed while the run is going
                recipe = json.load(open(args.recipe))
            pack, rep = run_layer(args, config, ck, ctx, Q, idx, ref, qs, recipe, tm)
            rep["seconds"] = time.time() - t0
            rep["timers"] = {k: round(v, 1) for k, v in tm.t.items()}
            if not args.no_save:
                with tm("save"):
                    tmp = os.path.join(args.out, f"layer-{idx:03d}.safetensors.tmp")
                    save_file(pack, tmp, metadata={"format": "pt", "layer": str(idx), "bits": json.dumps(rep["bits"])})
                    os.replace(tmp, os.path.join(args.out, f"layer-{idx:03d}.safetensors"))
                prog["next"] = idx + 1
                prog["reports"].append(rep)
                if (idx + 1) % args.state_every == 0 or idx == last:
                    with tm("state"):
                        torch.save({"next": idx + 1, "ref": ref, "qs": qs, "ids": ids}, state_path + ".tmp")
                        os.replace(state_path + ".tmp", state_path)
                        json.dump(prog, open(prog_path, "w"))
            del pack
            log(f"layer {idx:2d} {rep['type'][:7]} bits {rep['bits']} werr {json.dumps({k: round(v, 4) for k, v in rep['werr'].items()})} "
                f"per-token stream err median {rep['stream_err']:.4f} mean {rep['stream_err_mean']:.4f} p99 {rep['stream_err_p99']:.4f}  {rep['seconds']:.0f}s  "
                + " ".join(f"{k}={v:.0f}" for k, v in tm.t.items()))
            json.dump(rep, open(os.path.join(args.work, f"report-{idx:03d}.json"), "w"))
    log("done")


if __name__ == "__main__":
    main()
