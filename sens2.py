#!/usr/bin/env python
"""Sensitivity pass with per-token and robust statistics (the first pass pooled power over tokens, which about
1 % of tokens with very large norms dominate, and used the mean KL, which a few tokens dominate).

Probe: Amazon's MXFP4 routed experts in ONE layer (alpha = 1), and blends BF16 + alpha (MXFP4 - BF16) at
alpha = 0.5 for every fourth layer and alpha = 0.25 for a few, to see how the cost scales with the error.
Per probe, right after its layer: the noise it adds per token, |delta_t|^2 / |h_t|^2, as mean and median over
tokens. At the end of the model, against the BF16 stream: mean KL, median-token KL, KL with the top 1 % of
tokens dropped, top-1 disagreement, and the median per-token error of the final hidden state.
Also per layer on the BF16 stream: what the feed-forward gate lets in against the stream, per token."""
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
OUTJ = "/workspace/logs/sens2.json"
T = 1024
PER_KIND = 4
QUARTER = (2, 12, 24, 36, 48, 60)


def tok_noise(x, ref):
    r = (x - ref).double().square().sum(-1) / ref.double().square().sum(-1)     # per token
    r = r.flatten()
    return {"mean": r.mean().item(), "median": r.median().item(), "p99": torch.quantile(r, 0.99).item()}


def main():
    from transformers import AutoConfig, AutoTokenizer
    config = AutoConfig.from_pretrained(MODEL)
    config._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(MODEL)
    ck = E.Checkpoint(MODEL)
    ctx = E.Ctx(config)
    H, L = config.hidden_size, config.num_hidden_layers
    with torch.inference_mode():
        held, kinds_all = EV.build_rows(tok)
        pick = []
        for k in ("code", "technical", "prose", "chat"):
            pick += [i for i, x in enumerate(kinds_all) if x == k][:PER_KIND]
        ids = held[pick][:, :T].to(E.DEV)
        kinds = [kinds_all[i] for i in pick]
        R = ids.shape[0]
        moe_layers = [i for i in range(L) if config.mlp_layer_types[i] != "dense"]
        half = [l for l in moe_layers if l % 4 == 0]
        slot = {"ref": 0, "mxfp4": 1}
        for l in moe_layers:
            slot[f"a1.{l}"] = len(slot)
        for l in half:
            slot[f"a0.5.{l}"] = len(slot)
        for l in QUARTER:
            slot[f"a0.25.{l}"] = len(slot)
        emb = ck.load(["tok_embeddings.weight"])["tok_embeddings.weight"]
        S = torch.empty(len(slot), R, T, H, dtype=torch.float32, device=E.DEV)
        S[0] = emb[ids].float()
        S[1] = S[0]
        del emb
        started = {"ref", "mxfp4"}
        rec = {"layers": {}}
        E.log(f"{R} rows x {T} tokens, {len(slot)} streams, {S.numel() * 4 / 2**30:.1f} GiB")

        def fwd(layer, sparse, lt, x):
            out = torch.empty_like(x)
            for b in range(0, x.shape[0], 8):
                out[b:b + 8] = E.ffn_half(layer, sparse, E.attn_half(layer, ctx, lt, x[b:b + 8]))
            return out

        for idx in range(L):
            t0 = time.time()
            Tn = ck.load(ck.keys(f"layers.{idx}."))
            layer, sparse = E.build_layer(config, idx, Tn)
            lt = config.layer_types[idx]
            if not sparse:
                for name in sorted(started):
                    S[slot[name]] = fwd(layer, sparse, lt, S[slot[name]])
                del layer, Tn
                continue
            ex = layer.mlp.experts
            up_bf, dn_bf = ex.up_proj.data, ex.down_proj.data
            f = safe_open(os.path.join(MXDIR, f"model-{idx + 2:05d}-of-00065.safetensors"), framework="pt", device="cpu")
            up_mx = SE.mxfp4_stack(f, f"layers.{idx}.feed_forward.up_proj", up_bf.dtype)
            dn_mx = SE.mxfp4_stack(f, f"layers.{idx}.feed_forward.down_proj", dn_bf.dtype)
            ref_in = S[0].clone()
            new = {}
            ex.up_proj.data, ex.down_proj.data = up_mx, dn_mx
            new[f"a1.{idx}"] = fwd(layer, sparse, lt, ref_in)
            S[1] = fwd(layer, sparse, lt, S[1])
            for a, wanted in ((0.5, idx in half or idx in QUARTER), (0.25, idx in QUARTER)):
                if not wanted:
                    continue
                for i in range(0, up_mx.shape[0], 32):          # halve the distance to BF16 again, in place
                    up_mx[i:i + 32] = (0.5 * up_bf[i:i + 32].float() + 0.5 * up_mx[i:i + 32].float()).to(up_bf.dtype)
                    dn_mx[i:i + 32] = (0.5 * dn_bf[i:i + 32].float() + 0.5 * dn_mx[i:i + 32].float()).to(dn_bf.dtype)
                if f"a{a}.{idx}" in slot:
                    new[f"a{a}.{idx}"] = fwd(layer, sparse, lt, ref_in)
            ex.up_proj.data, ex.down_proj.data = up_bf, dn_bf
            del up_mx, dn_mx
            # what the feed-forward gate lets in against the stream, per token, on the BF16 rows
            branch = layer.self_attn.o_proj.weight.dtype
            gate = layer.feedforward_residual_gate.weight.float().sigmoid()
            rat = []
            for b in range(0, R, 8):
                mid = E.attn_half(layer, ctx, lt, ref_in[b:b + 8])
                y = layer.post_feedforward_layernorm(E.moe_forward(layer.mlp, layer.pre_feedforward_layernorm(mid).to(branch)).float())
                nxt = layer.feedforward_residual_gate(y, mid)
                rat.append(((gate * y).double().square().sum(-1) / nxt.double().square().sum(-1)).flatten())
            rat = torch.cat(rat)
            for name in sorted(started - {"mxfp4"}):
                S[slot[name]] = fwd(layer, sparse, lt, S[slot[name]])
            ref_out = S[0]
            lr = {"inject_ratio_mean": rat.mean().item(), "inject_ratio_median": rat.median().item(),
                  "mxfp4_all": tok_noise(S[1], ref_out)}
            for name, x in new.items():
                lr[name.rsplit(".", 1)[0]] = tok_noise(x, ref_out)
                S[slot[name]] = x
                started.add(name)
            rec["layers"][str(idx)] = lr
            E.log(f"layer {idx:2d}: gate lets in {lr['inject_ratio_mean']:.3f} of token power (median {lr['inject_ratio_median']:.3f}); "
                  f"MXFP4 here adds per-token noise mean {lr['a1']['mean']:.2e} median {lr['a1']['median']:.2e}; "
                  f"all-MXFP4 stream per-token error median {lr['mxfp4_all']['median'] ** 0.5:.4f}; {time.time() - t0:.0f}s")
            del layer, Tn, new, ref_in
            torch.cuda.empty_cache()

        top = ck.load(["norm.weight", "output.weight"])
        nw, W = top["norm.weight"].float(), top["output.weight"]

        def logp(x):
            x = F.rms_norm(x.float(), (H,), nw, config.rms_norm_eps).to(E.BF16)[:-1]
            return torch.cat([F.log_softmax(x[i:i + 512].float() @ W.float().T, dim=-1) for i in range(0, x.shape[0], 512)])

        lr_all = [logp(S[0][r]) for r in range(R)]
        rec["streams"] = {}
        for name, i in slot.items():
            if name == "ref":
                continue
            kls, agree = [], []
            for r in range(R):
                lq = logp(S[i][r])
                kls.append((lr_all[r].exp() * (lr_all[r] - lq)).sum(-1))
                agree.append((lr_all[r].argmax(-1) == lq.argmax(-1)).float())
            kl = torch.stack(kls)
            flat = kl.flatten()
            srt = flat.sort().values
            keep = srt[:int(flat.numel() * 0.99)]
            hid = tok_noise(S[i], S[0])
            rec["streams"][name] = {
                "kl_mean": flat.mean().item(), "kl_median": flat.median().item(), "kl_trim99": keep.mean().item(),
                "disagree": 1.0 - torch.stack(agree).mean().item(), "final_hidden_noise_median": hid["median"],
                "final_hidden_noise_mean": hid["mean"],
                "kl_mean_by_kind": {k: torch.stack([kl[r] for r in range(R) if kinds[r] == k]).mean().item() for k in sorted(set(kinds))},
                "kl_trim99_natural": (lambda v: v.sort().values[:int(v.numel() * 0.99)].mean().item())(
                    torch.stack([kl[r] for r in range(R) if kinds[r] != "chat"]).flatten())}
        json.dump(rec, open(OUTJ, "w"), indent=1)
        m = rec["streams"]["mxfp4"]
        E.log(f"Amazon MXFP4, all layers: KL mean {m['kl_mean']:.5f}, 99 %-trimmed {m['kl_trim99']:.5f}, median token {m['kl_median']:.2e}, "
              f"top-1 disagreement {100 * m['disagree']:.2f} %, final hidden per-token error median {m['final_hidden_noise_median'] ** 0.5:.4f}")
        for stat in ("kl_mean", "kl_trim99", "kl_median", "disagree", "final_hidden_noise_median"):
            tot = sum(rec["streams"][f"a1.{l}"][stat] for l in moe_layers)
            E.log(f"additivity, {stat}: sum of the 63 single-layer probes {tot:.3e} against all layers {m[stat]:.3e} (ratio {tot / max(m[stat], 1e-30):.2f})")
        for l in moe_layers:
            p = rec["streams"][f"a1.{l}"]
            n = rec["layers"][str(l)]["a1"]
            line = (f"layer {l:2d}: noise mean {n['mean']:.2e} median {n['median']:.2e} | KL mean {p['kl_mean']:.2e} trim {p['kl_trim99']:.2e} "
                    f"median {p['kl_median']:.2e} disagree {100 * p['disagree']:.2f} % final-hidden {p['final_hidden_noise_median']:.2e}")
            for a in ("0.5", "0.25"):
                q = rec["streams"].get(f"a{a}.{l}")
                if q:
                    line += (f" | alpha {a}: trim x{q['kl_trim99'] / max(p['kl_trim99'], 1e-30):.2f} median x{q['kl_median'] / max(p['kl_median'], 1e-30):.2f} "
                             f"hidden x{q['final_hidden_noise_median'] / max(p['final_hidden_noise_median'], 1e-30):.2f}")
            E.log(line)
    E.log("sens2 done")


if __name__ == "__main__":
    main()
