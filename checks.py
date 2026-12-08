#!/usr/bin/env python
"""Two checks.

E1  The driver's layer forward against transformers' own ErgoDecoderLayer.forward (its ErgoMoE path included)
    on the same inputs, for a sliding layer and a full-attention layer.
E2  The real pack's layer 1, all 256 experts: the error of each expert's output against BF16 on calibration
    rows and on held-out rows (by kind), with Amazon's MXFP4 on the same tokens for reference."""
import json
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergoq as E
import evalpack as EV
import cmp_l1 as C

MODEL = "/workspace/models/Ergo-bf16"
PACK = "/workspace/out/Ergo-EXL3-3.25bpw/layer-001.safetensors"
MX = "/workspace/models/Ergo-mxfp4/model-00003-of-00065.safetensors"


def main():
    from transformers import AutoConfig, AutoTokenizer
    config = AutoConfig.from_pretrained(MODEL)
    config._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(MODEL)
    ck = E.Checkpoint(MODEL)
    ctx = E.Ctx(config)
    Q = E.Quant("/workspace/work_pilot")
    H = config.hidden_size
    out = {}
    with torch.inference_mode():
        held, kinds = EV.build_rows(tok)
        cal = E.calibration_rows(MODEL, 400, 2048, config.vocab_size, 40)
        n_txt = 400 - E.n_random_rows(360)
        pick = torch.linspace(0, n_txt - 1, 48).long()
        ids = torch.cat([cal[pick], held])
        n_cal_tok = 48 * 2048
        emb = ck.load(["tok_embeddings.weight"])["tok_embeddings.weight"]
        h = emb[ids.to(E.DEV)].float()
        del emb

        # ---- E1
        hs = h[48:50, :768].clone()            # two held-out rows, longer than the 512-token window
        for idx in range(4):
            T = ck.load(ck.keys(f"layers.{idx}."))
            layer, sparse = E.build_layer(config, idx, T)
            lt = config.layer_types[idx]
            mine = E.ffn_half(layer, sparse, E.attn_half(layer, ctx, lt, hs))
            masks, pe, pos = ctx.get(hs.shape[0], hs.shape[1])
            try:
                ref = layer(hs, position_embeddings=pe.get(lt), attention_mask=masks[lt], cache=None, position_ids=pos)
                ref = ref[0] if isinstance(ref, tuple) else ref
                r = {"layer": idx, "type": lt, "mlp": "moe" if sparse else "dense",
                     "rel_rms": E.rel_rms(mine, ref), "max_abs_diff": (mine - ref).abs().max().item(),
                     "stream_rms": ref.square().mean().sqrt().item(), "bit_equal_share": (mine == ref).float().mean().item()}
            except Exception as ex:  # the transformers experts backend may not run here
                r = {"layer": idx, "type": lt, "error": f"{type(ex).__name__}: {str(ex)[:200]}"}
            E.log("E1 " + json.dumps({k: (round(v, 7) if isinstance(v, float) else v) for k, v in r.items()}))
            out.setdefault("E1", []).append(r)
            hs = mine
            del layer, T
            torch.cuda.empty_cache()

        # ---- E2
        T0 = ck.load(ck.keys("layers.0."))
        l0, sp0 = E.build_layer(config, 0, T0)
        for b in range(0, h.shape[0], 8):
            h[b:b + 8] = E.ffn_half(l0, sp0, E.attn_half(l0, ctx, config.layer_types[0], h[b:b + 8]))
        del l0, T0
        T1 = ck.load(ck.keys("layers.1."))
        l1, _ = E.build_layer(config, 1, T1)
        X, IDX = [], []
        for b in range(0, h.shape[0], 8):
            m = E.attn_half(l1, ctx, config.layer_types[1], h[b:b + 8])
            x = l1.pre_feedforward_layernorm(m).to(E.BF16).reshape(-1, H)
            _, w_, i_ = l1.mlp.gate(x)
            X.append(x)
            IDX.append(i_)
        X, IDX = torch.cat(X), torch.cat(IDX)
        tok_kind = ["calibration"] * 48 + kinds
        row_of = torch.arange(X.shape[0], device=E.DEV) // 2048
        kind_names = ["calibration", "code", "technical", "prose", "chat"]
        kind_id = torch.tensor([kind_names.index(k) for k in tok_kind], device=E.DEV)[row_of]
        ex = l1.mlp.experts
        scale, eps = ex.post_expert_norm.weight, ex.post_expert_norm.eps
        f = safe_open(PACK, framework="pt", device=str(E.DEV))
        fm = safe_open(MX, framework="pt", device="cpu")
        NE = ex.up_proj.shape[0]
        num = {v: torch.zeros(NE, len(kind_names) + 1, dtype=torch.float64) for v in ("pack", "mxfp4")}
        den = torch.zeros(NE, len(kind_names) + 1, dtype=torch.float64)
        cnt = torch.zeros(NE, len(kind_names) + 1)

        def yout(x, up, dn, e):
            return F.rms_norm(E.relu2(x.float() @ up) @ dn, (H,), eps=eps) * scale[e]

        for e in range(NE):
            rows = (IDX == e).any(dim=1).nonzero().flatten()
            x, kid = X[rows], kind_id[rows]
            up, dn = ex.up_proj[e].float(), ex.down_proj[e].float()
            y_ref = yout(x, up, dn, e)
            ot = lambda n: {s: f.get_tensor(f"layers.1.feed_forward.{n}.{e}.{s}") for s in ("trellis", "suh", "svh", "mul1")}
            ys = {"pack": yout(x, Q.recon(ot("up_proj"), H, up.shape[1]).float(), Q.recon(ot("down_proj"), up.shape[1], H).float(), e)}
            if e < 64:
                ys["mxfp4"] = yout(x, C.mxfp4(fm, "layers.1.feed_forward.up_proj", e).T, C.mxfp4(fm, "layers.1.feed_forward.down_proj", e).T, e)
            for k in range(len(kind_names) + 1):
                m = (kid == k) if k < len(kind_names) else (kid > 0)        # last column: all held-out kinds
                if m.any():
                    den[e, k] = y_ref[m].double().square().sum().item()
                    cnt[e, k] = int(m.sum())
                    for v, y in ys.items():
                        num[v][e, k] = (y[m] - y_ref[m]).double().square().sum().item()
        cols = kind_names + ["held-out (all)"]
        res = {}
        for v in ("pack", "mxfp4"):
            n_e = NE if v == "pack" else 64
            err = (num[v][:n_e] / den[:n_e].clamp_min(1e-30)).sqrt()
            res[v] = {}
            for k, name in enumerate(cols):
                col = err[:, k][cnt[:n_e, k] > 0]
                res[v][name] = {"experts": int(col.numel()), "mean": col.mean().item(), "median": col.median().item(),
                                "p95": col.quantile(0.95).item(), "max": col.max().item()}
                E.log(f"E2 {v:>6} {name:<15} experts {col.numel():3d}  mean {col.mean():.4f}  median {col.median():.4f}  p95 {col.quantile(0.95):.4f}  max {col.max():.4f}")
        c_all = cnt[:, -1]
        E.log(f"E2 held-out routed tokens an expert: min {int(c_all.min())} median {int(c_all.median())} max {int(c_all.max())}; "
              f"calibration-sample routed tokens an expert: min {int(cnt[:, 0].min())} max {int(cnt[:, 0].max())}")
        rep = json.load(open("/workspace/work/report-001.json")) if os.path.exists("/workspace/work/report-001.json") else {}
        E.log(f"E2 full calibration set, routed tokens an expert at layer 1: min {rep.get('routed_min')} max {rep.get('routed_max')}")
        out["E2"] = res
        out["E2_routed"] = {"min": rep.get("routed_min"), "max": rep.get("routed_max")}
    json.dump(out, open("/workspace/logs/checks.json", "w"), indent=1)
    E.log("checks done")


if __name__ == "__main__":
    main()
