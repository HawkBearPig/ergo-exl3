#!/usr/bin/env python
"""Where along the depth is a bit worth most, measured end to end.

Single-layer probes do not add up in this model (small differences are amplified until they saturate), so the
value of precision at a depth has to be measured with every layer perturbed at once. Each stream runs the whole
model with the routed experts' error scaled by a per-layer factor alpha: the branch output is
BF16 + alpha (MXFP4 - BF16) on the stream's own inputs, so alpha = 1 is Amazon's 4-bit release, alpha = 0.5 the
same error at half the size (what one more bit buys), alpha = 0 the BF16 model.

Profiles: uniform scalings; half the error in the early half, the late half, or one quarter of the depth; and
tiny perturbations (the floor any difference at all produces). Reported per stream: the per-token stream error
by depth and, at the end, KL (mean, median token, without the top 1 %), top-1 disagreement and the final
hidden state's per-token error, against BF16."""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergoq as E
import evalpack as EV
import sens as SE

MODEL = "/workspace/models/Ergo-bf16"
MXDIR = "/workspace/models/Ergo-mxfp4"
OUTJ = "/workspace/logs/shape.json"
T = 1024
PER_KIND = 4


PROFILES = {
    "uniform 1.0 (MXFP4)": lambda l: 1.0,
    "uniform 0.7": lambda l: 0.7,
    "uniform 0.5": lambda l: 0.5,
    "uniform 0.35": lambda l: 0.35,
    "uniform 0.25": lambda l: 0.25,
    "half error in layers 1-31": lambda l: 0.5 if l <= 31 else 1.0,
    "half error in layers 32-63": lambda l: 0.5 if l >= 32 else 1.0,
    "half error in layers 1-15": lambda l: 0.5 if l <= 15 else 1.0,
    "half error in layers 16-31": lambda l: 0.5 if 16 <= l <= 31 else 1.0,
    "half error in layers 32-47": lambda l: 0.5 if 32 <= l <= 47 else 1.0,
    "half error in layers 48-63": lambda l: 0.5 if l >= 48 else 1.0,
    "tiny (1/32) in layer 1 only": lambda l: 1 / 32 if l == 1 else 0.0,
    "tiny (1/32) in every layer": lambda l: 1 / 32,
}


def main():
    from transformers import AutoConfig, AutoTokenizer
    config = AutoConfig.from_pretrained(MODEL)
    config._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(MODEL)
    ck = E.Checkpoint(MODEL)
    ctx = E.Ctx(config)
    H, L = config.hidden_size, config.num_hidden_layers
    names = list(PROFILES)
    with torch.inference_mode():
        held, kinds_all = EV.build_rows(tok)
        pick = []
        for k in EV.ALL_KINDS:
            pick += [i for i, x in enumerate(kinds_all) if x == k][:PER_KIND]
        ids = held[pick][:, :T].to(E.DEV)
        kinds = [kinds_all[i] for i in pick]
        R = ids.shape[0]
        emb = ck.load(["tok_embeddings.weight"])["tok_embeddings.weight"]
        S = torch.empty(1 + len(names), R, T, H, dtype=torch.float32, device=E.DEV)
        S[:] = emb[ids].float()
        del emb
        E.log(f"{R} rows x {T} tokens ({', '.join(f'{k} {kinds.count(k)}' for k in EV.ALL_KINDS)}), {len(names)} profiles")
        depth = {n: [] for n in names}
        for idx in range(L):
            t0 = time.time()
            Tn = ck.load(ck.keys(f"layers.{idx}."))
            layer, sparse = E.build_layer(config, idx, Tn)
            lt = config.layer_types[idx]
            branch = layer.self_attn.o_proj.weight.dtype
            if sparse:
                ex = layer.mlp.experts
                up_bf, dn_bf = ex.up_proj.data, ex.down_proj.data
                f = safe_open(os.path.join(MXDIR, f"model-{idx + 2:05d}-of-00065.safetensors"), framework="pt", device="cpu")
                up_mx = SE.mxfp4_stack(f, f"layers.{idx}.feed_forward.up_proj", up_bf.dtype)
                dn_mx = SE.mxfp4_stack(f, f"layers.{idx}.feed_forward.down_proj", dn_bf.dtype)
            for s in range(S.shape[0]):
                a = 0.0 if s == 0 or not sparse else float(PROFILES[names[s - 1]](idx))
                for b in range(0, R, 8):
                    mid = E.attn_half(layer, ctx, lt, S[s, b:b + 8])
                    x = layer.pre_feedforward_layernorm(mid).to(branch)
                    if not sparse:
                        y = layer.mlp(x).float()
                    else:
                        y = E.moe_forward(layer.mlp, x).float()
                        if a > 0:
                            ex.up_proj.data, ex.down_proj.data = up_mx, dn_mx
                            y_mx = E.moe_forward(layer.mlp, x).float()
                            ex.up_proj.data, ex.down_proj.data = up_bf, dn_bf
                            y = y_mx if a == 1.0 else y + a * (y_mx - y)
                    S[s, b:b + 8] = layer.feedforward_residual_gate(layer.post_feedforward_layernorm(y), mid)
            for i, n in enumerate(names):
                depth[n].append(E.tok_err(S[i + 1], S[0])[0])
            if idx % 4 == 3 or idx == L - 1:
                E.log(f"layer {idx:2d} per-token stream error (median): " + "  ".join(f"[{n.split(' (')[0]}] {depth[n][-1]:.4f}" for n in names)
                      + f"  {time.time() - t0:.0f}s")
            del layer, Tn
            if sparse:
                del up_mx, dn_mx
            torch.cuda.empty_cache()

        top = ck.load(["norm.weight", "output.weight"])
        nw, W = top["norm.weight"].float(), top["output.weight"]

        def logp(x):
            x = F.rms_norm(x.float(), (H,), nw, config.rms_norm_eps).to(E.BF16)[:-1]
            return torch.cat([F.log_softmax(x[i:i + 512].float() @ W.float().T, dim=-1) for i in range(0, x.shape[0], 512)])

        lr_all = [logp(S[0][r]) for r in range(R)]
        out = {"depth": depth, "final": {}}
        nat = [r for r in range(R) if kinds[r] in ("code", "technical", "prose")]
        for i, n in enumerate(names):
            kls, agree = [], []
            for r in range(R):
                lq = logp(S[i + 1][r])
                kls.append((lr_all[r].exp() * (lr_all[r] - lq)).sum(-1))
                agree.append((lr_all[r].argmax(-1) == lq.argmax(-1)).float())
            kl, ag = torch.stack(kls), torch.stack(agree)

            def stats(rows):
                v = kl[rows].flatten()
                srt = v.sort().values
                return {"kl": v.mean().item(), "kl_trim99": srt[:int(0.99 * v.numel())].mean().item(), "kl_median": v.median().item(),
                        "disagree": 1.0 - ag[rows].mean().item()}

            med, mean, p99 = E.tok_err(S[i + 1], S[0])
            out["final"][n] = {"all": stats(list(range(R))), "natural": stats(nat),
                               "chat": stats([r for r in range(R) if kinds[r] == "chat"]),
                               "tools": stats([r for r in range(R) if kinds[r] == "tools"]),
                               "hidden_err_median": med, "hidden_err_mean": mean}
            a, nt = out["final"][n]["all"], out["final"][n]["natural"]
            E.log(f"{n:<30} KL mean {a['kl']:.5f} trimmed {a['kl_trim99']:.5f} median {a['kl_median']:.2e} disagree {100 * a['disagree']:.2f} % | "
                  f"natural text: KL mean {nt['kl']:.5f} trimmed {nt['kl_trim99']:.5f} disagree {100 * nt['disagree']:.2f} % | "
                  f"final hidden per-token error median {med:.4f}")
        json.dump(out, open(OUTJ, "w"), indent=1)
    E.log("shape done")


if __name__ == "__main__":
    main()
