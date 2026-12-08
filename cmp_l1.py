#!/usr/bin/env python
"""Layer 1, routed experts 0..n-1: the error each format leaves in an expert's output (after its own RMS norm
and scale, on the tokens the router sends it), against the BF16 expert on the same inputs. Formats: Amazon's
MXFP4 pack, and the EXL3 pilot packs at 3 and 4 bits in the four up/down combinations."""
import json
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergoq as E

MODEL = "/workspace/models/Ergo-bf16"
MX = "/workspace/models/Ergo-mxfp4/model-00003-of-00065.safetensors"
NE = int(sys.argv[1]) if len(sys.argv) > 1 else 32
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
ROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 32
PACKS = {k: f"/workspace/pilot/k{k}{TAG}/layer-001.safetensors" for k in (2, 3, 4, 5)}
CAL = "/workspace/exllamav3/exllamav3/conversion/standard_cal_data"
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)


def mxfp4(f, name, e):
    """(out, in) fp32 of expert e"""
    q = f.get_slice(name)[e].to(E.DEV)
    s = f.get_slice(name + "_scale")[e].to(E.DEV)
    out, half = q.shape
    c = torch.empty(out, half * 2, dtype=torch.uint8, device=E.DEV)
    c[:, 0::2] = q & 15
    c[:, 1::2] = q >> 4
    v = E2M1.to(E.DEV)[(c & 7).long()] * torch.where((c & 8) != 0, -1.0, 1.0)
    blk = (half * 2) // s.shape[1]
    # table lookup: torch.exp2 is a runtime-compiled kernel, which this torch build cannot compile for sm_103
    pow2 = torch.tensor([2.0 ** (i - 127) for i in range(256)], dtype=torch.float32, device=E.DEV)
    return v * pow2[s.long()].repeat_interleave(blk, dim=1)


def main():
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(MODEL)
    config._attn_implementation = "sdpa"
    ck = E.Checkpoint(MODEL)
    ctx = E.Ctx(config)
    Q = E.Quant("/workspace/work_pilot")
    H = config.hidden_size
    with torch.inference_mode():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        held = []
        for fn, chars, n in (("wiki.utf8", 260000, 8), ("code.utf8", 260000, 8), ("technical.utf8", 50000, 3), ("tiny.utf8", 40000, 3)):
            t = tok.encode(open(os.path.join(CAL, fn), encoding="utf8").read()[-chars:], add_special_tokens=False)
            assert len(t) >= n * 2047, (fn, len(t))
            held += [[tok.bos_token_id] + t[i * 2047:(i + 1) * 2047] for i in range(n)]
        cal = E.calibration_rows(MODEL, ROWS, 2048, config.vocab_size)
        n_in = min(24, int(cal.shape[0] * 0.8))
        pick = torch.linspace(0, int(cal.shape[0] * 0.84) - 1, n_in).long()
        ids = torch.cat([cal[pick], torch.tensor(held, dtype=torch.long)])
        n_in_tok = n_in * 2048
        h = ck.load(["tok_embeddings.weight"])["tok_embeddings.weight"][ids.to(E.DEV)].float()
        T0 = ck.load(ck.keys("layers.0."))
        l0, sp0 = E.build_layer(config, 0, T0)
        for b in range(0, h.shape[0], 8):
            h[b:b + 8] = E.ffn_half(l0, sp0, E.attn_half(l0, ctx, config.layer_types[0], h[b:b + 8]))
        del l0, T0
        T1 = ck.load(ck.keys("layers.1."))
        l1, _ = E.build_layer(config, 1, T1)
        X, IDX, W = [], [], []
        for b in range(0, h.shape[0], 8):
            m = E.attn_half(l1, ctx, config.layer_types[1], h[b:b + 8])
            x = l1.pre_feedforward_layernorm(m).to(E.BF16).reshape(-1, H)
            _, w_, i_ = l1.mlp.gate(x)
            X.append(x); IDX.append(i_); W.append(w_)
        X, IDX = torch.cat(X), torch.cat(IDX)
        is_held = torch.arange(X.shape[0], device=E.DEV) >= n_in_tok
        ex = l1.mlp.experts
        scale, eps = ex.post_expert_norm.weight, ex.post_expert_norm.eps
        packs = {k: safe_open(p, framework="pt", device=str(E.DEV)) for k, p in PACKS.items() if os.path.exists(p)}
        fm = safe_open(MX, framework="pt", device="cpu")

        def exl3(K, which, e, k, n):
            f = packs[K]
            name = f"layers.1.feed_forward.{which}.{e}"
            ot = {s: f.get_tensor(f"{name}.{s}") for s in ("trellis", "suh", "svh", "mul1")}
            return Q.recon(ot, k, n).float()

        def out(x, up, dn, e):
            a = E.relu2(x.float() @ up)
            return a, F.rms_norm(a @ dn, (H,), eps=eps) * scale[e]

        accs = {}
        for split, e in [(sp, e) for sp in ("calibration tokens", "held-out tokens") for e in range(NE)]:
            acc = accs.setdefault(split, {})
            rows = ((IDX == e).any(dim=1) & (is_held if split.startswith("held") else ~is_held)).nonzero().flatten()
            x = X[rows]
            up, dn = ex.up_proj[e].float(), ex.down_proj[e].float()
            a_ref, y_ref = out(x, up, dn, e)
            variants = {"mxfp4": (mxfp4(fm, "layers.1.feed_forward.up_proj", e).T,
                                  mxfp4(fm, "layers.1.feed_forward.down_proj", e).T)}
            for ku in packs:
                for kd in packs:
                    variants[f"exl3 up{ku} down{kd}"] = (exl3(ku, "up_proj", e, H, up.shape[1]),
                                                         exl3(kd, "down_proj", e, up.shape[1], H))
            for name, (u, d) in variants.items():
                a, y = out(x, u, d, e)
                r = acc.setdefault(name, {"y": [], "a": [], "wu": [], "wd": [], "cos": []})
                r["y"].append(E.rel_rms(y, y_ref))
                r["a"].append(E.rel_rms(a, a_ref))
                r["wu"].append(E.rel_rms(u, up))
                r["wd"].append(E.rel_rms(d, dn))
                r["cos"].append(F.cosine_similarity(y, y_ref, dim=-1).mean().item())
            if e == 0:
                E.log(f"{split}: expert 0 has {rows.numel()} routed tokens")
        mean = lambda v: sum(v) / len(v)
        out_all = {}
        for split, acc in accs.items():
            res = {n: {k: round(mean(v), 5) for k, v in r.items()} for n, r in acc.items()}
            out_all[split] = res
            E.log(f"{split}: {NE} experts of layer 1, calibration {ROWS} rows; mean over experts of the relative RMS error against BF16")
            E.log(f"{'format':<22} {'up weight':>10} {'down weight':>12} {'activation':>11} {'expert output':>14} {'cosine':>8}")
            for n, r in res.items():
                E.log(f"{n:<22} {r['wu']:>10.4f} {r['wd']:>12.4f} {r['a']:>11.4f} {r['y']:>14.4f} {r['cos']:>8.5f}")
        json.dump(out_all, open(f"/workspace/logs/cmp_l1{TAG}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
