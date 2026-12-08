#!/usr/bin/env python
"""Sensitivity pass: what expert error at each layer costs at the model's output.

Probe: Amazon's own MXFP4 routed experts, a realistic quantization error available for every layer. One pass
carries, on held-out rows:

  ref        the BF16 model
  probe L    BF16 everywhere except layer L, whose routed experts are the MXFP4 ones (one stream a MoE layer)
  half L     the same with half the weight difference (BF16 + 0.5 (MXFP4 - BF16)), for a subset of layers:
             if cost is quadratic in the error, its output KL is a quarter of probe L's
  mxfp4      every layer's routed experts MXFP4: Amazon's 4-bit release itself

For each probe it records the noise the swap adds to the residual stream right after layer L (measured over all
experts, as a share of stream power) and KL(ref || probe) on the next-token distributions at the end. The ratio
of the two is the layer's output sensitivity; the sum of the probes' KLs against the mxfp4 stream's KL says
whether layers' costs add."""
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

MODEL = "/workspace/models/Ergo-bf16"
MXDIR = "/workspace/models/Ergo-mxfp4"
OUTJ = "/workspace/logs/sens.json"
T = 1024
PER_KIND = 4
HALF = (2, 8, 16, 24, 32, 40, 48, 56)
E2M1 = [0, .5, 1, 1.5, 2, 3, 4, 6]


def mxfp4_stack(f, name, dtype):
    """Whole expert stack of a layer, [E, in, out] in `dtype` (MXFP4 values are exact in bf16)"""
    q, s = f.get_tensor(name), f.get_tensor(name + "_scale")           # [E, out, in/2] u8, [E, out, in/32] u8
    lut = torch.tensor(E2M1 + [-v for v in E2M1], dtype=torch.float32, device=E.DEV)   # code 8..15: sign bit set
    pow2 = torch.tensor([2.0 ** (i - 127) for i in range(256)], dtype=torch.float32, device=E.DEV)
    out = []
    for i in range(0, q.shape[0], 32):
        qq = q[i:i + 32].to(E.DEV)
        c = torch.stack([qq & 15, qq >> 4], dim=-1).flatten(-2)          # low nibble first
        v = lut[c.long()]
        blk = v.shape[-1] // s.shape[-1]
        v = v * pow2[s[i:i + 32].to(E.DEV).long()].repeat_interleave(blk, dim=-1)
        out.append(v.transpose(1, 2).contiguous().to(dtype))
    return torch.cat(out)


def kl_stats(lr_all, hq, W, nw, eps, ids, kinds):
    H = hq.shape[-1]
    res = {}
    for r in range(ids.shape[0]):
        x = F.rms_norm(hq[r].float(), (H,), nw, eps).to(E.BF16)[:-1]
        for i in range(0, x.shape[0], 512):
            lq = F.log_softmax(x[i:i + 512].float() @ W.float().T, dim=-1)
            lr = lr_all[r][i:i + 512]
            t = ids[r, 1 + i:1 + i + 512]
            kl = (lr.exp() * (lr - lq)).sum(-1)
            for k in (kinds[r], "all"):
                d = res.setdefault(k, {"kl": 0.0, "agree": 0.0, "nll": 0.0, "n": 0})
                d["kl"] += kl.sum().item()
                d["agree"] += (lr.argmax(-1) == lq.argmax(-1)).float().sum().item()
                d["nll"] += -lq.gather(1, t[:, None]).sum().item()
                d["n"] += t.numel()
    return {k: {"kl": d["kl"] / d["n"], "top1_agreement": d["agree"] / d["n"], "ppl": float(torch.tensor(d["nll"] / d["n"]).exp())}
            for k, d in res.items()}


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
        slot = {"ref": 0, "mxfp4": 1}
        for l in moe_layers:
            slot[f"probe{l}"] = len(slot)
        for l in HALF:
            slot[f"half{l}"] = len(slot)
        emb = ck.load(["tok_embeddings.weight"])["tok_embeddings.weight"]
        S = torch.empty(len(slot), R, T, H, dtype=torch.float32, device=E.DEV)
        S[0] = emb[ids].float()
        S[1] = S[0]
        del emb
        started = {"ref", "mxfp4"}
        rec = {}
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
            up_mx = mxfp4_stack(f, f"layers.{idx}.feed_forward.up_proj", up_bf.dtype)
            dn_mx = mxfp4_stack(f, f"layers.{idx}.feed_forward.down_proj", dn_bf.dtype)
            assert up_mx.shape == up_bf.shape and dn_mx.shape == dn_bf.shape, (up_mx.shape, up_bf.shape)
            werr = (E.rel_rms(up_mx[0], up_bf[0]), E.rel_rms(dn_mx[0], dn_bf[0]))
            ref_in = S[0].clone()
            # MXFP4 experts: the new probe of this layer (from the reference input) and the all-MXFP4 stream
            ex.up_proj.data, ex.down_proj.data = up_mx, dn_mx
            new_probe = fwd(layer, sparse, lt, ref_in)
            S[1] = fwd(layer, sparse, lt, S[1])
            new_half = None
            if idx in HALF:
                # halfway between BF16 and MXFP4, written over the MXFP4 stack 32 experts at a time
                for i in range(0, up_mx.shape[0], 32):
                    up_mx[i:i + 32] = (0.5 * up_bf[i:i + 32].float() + 0.5 * up_mx[i:i + 32].float()).to(up_bf.dtype)
                    dn_mx[i:i + 32] = (0.5 * dn_bf[i:i + 32].float() + 0.5 * dn_mx[i:i + 32].float()).to(dn_bf.dtype)
                new_half = fwd(layer, sparse, lt, ref_in)
            ex.up_proj.data, ex.down_proj.data = up_bf, dn_bf
            del up_mx, dn_mx
            # BF16 layer: the reference and every probe started at an earlier layer
            for name in sorted(started - {"mxfp4"}):
                S[slot[name]] = fwd(layer, sparse, lt, S[slot[name]])
            ref_out = S[0]
            den = ref_out.double().square().sum().item()
            rec[f"probe{idx}"] = {"layer": idx, "stream_noise_share": (new_probe - ref_out).double().square().sum().item() / den,
                                  "mxfp4_weight_err_expert0": werr}
            S[slot[f"probe{idx}"]] = new_probe
            started.add(f"probe{idx}")
            if new_half is not None:
                rec[f"half{idx}"] = {"layer": idx, "stream_noise_share": (new_half - ref_out).double().square().sum().item() / den}
                S[slot[f"half{idx}"]] = new_half
                started.add(f"half{idx}")
            rec.setdefault("mxfp4", {"stream_noise_share_by_layer": []})["stream_noise_share_by_layer"].append(
                (S[1] - ref_out).double().square().sum().item() / den)
            E.log(f"layer {idx:2d}: MXFP4 experts here add {rec[f'probe{idx}']['stream_noise_share']:.3e} of stream power "
                  f"(rel RMS {rec[f'probe{idx}']['stream_noise_share'] ** 0.5:.4f}); all-MXFP4 stream at "
                  f"{rec['mxfp4']['stream_noise_share_by_layer'][-1] ** 0.5:.4f}; {time.time() - t0:.0f}s")
            del layer, Tn, new_probe, new_half, ref_in
            torch.cuda.empty_cache()

        top = ck.load(["norm.weight", "output.weight"])
        nw, W = top["norm.weight"].float(), top["output.weight"]
        lr_all = []
        nll, n = 0.0, 0
        for r in range(R):
            x = F.rms_norm(S[0][r].float(), (H,), nw, config.rms_norm_eps).to(E.BF16)[:-1]
            lr = torch.cat([F.log_softmax(x[i:i + 512].float() @ W.float().T, dim=-1) for i in range(0, x.shape[0], 512)])
            lr_all.append(lr)
            nll += -lr.gather(1, ids[r, 1:, None]).sum().item()
            n += lr.shape[0]
        rec["ref"] = {"ppl": float(torch.tensor(nll / n).exp()), "tokens": n}
        for name, i in slot.items():
            if name == "ref":
                continue
            rec[name].update(kl_stats(lr_all, S[i], W, nw, config.rms_norm_eps, ids, kinds))
        # summary
        probes = [rec[f"probe{l}"] for l in moe_layers]
        tot = sum(p["all"]["kl"] for p in probes)
        E.log(f"BF16 perplexity {rec['ref']['ppl']:.4f} on {n} held-out tokens")
        E.log(f"Amazon MXFP4 (all layers): KL {rec['mxfp4']['all']['kl']:.5f}, top-1 agreement {100 * rec['mxfp4']['all']['top1_agreement']:.2f} %, "
              f"perplexity {rec['mxfp4']['all']['ppl']:.4f}; by kind: " +
              ", ".join(f"{k} KL {rec['mxfp4'][k]['kl']:.5f}" for k in ("code", "technical", "prose", "chat")))
        E.log(f"sum of the 63 single-layer probes' KL: {tot:.5f} (additivity: ratio to the all-layer KL {tot / rec['mxfp4']['all']['kl']:.3f})")
        for l in moe_layers:
            p = rec[f"probe{l}"]
            p["kl_per_noise"] = p["all"]["kl"] / p["stream_noise_share"]
            line = f"layer {l:2d}: stream noise {p['stream_noise_share']:.3e}  KL {p['all']['kl']:.3e}  KL per unit noise {p['kl_per_noise']:.3f}"
            if f"half{l}" in rec:
                hp = rec[f"half{l}"]
                line += f"  | half probe: noise ratio {hp['stream_noise_share'] / p['stream_noise_share']:.3f} KL ratio {hp['all']['kl'] / p['all']['kl']:.3f} (0.25 if quadratic)"
            E.log(line)
        json.dump(rec, open(OUTJ, "w"), indent=1)
    E.log("sens done")


if __name__ == "__main__":
    main()
