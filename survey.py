#!/usr/bin/env python
"""Per-layer survey for the bit allocation. BF16 states of the calibration rows and of held-out rows are
carried through the model. At every MoE layer, 8 experts spanning the range of routed-token counts are
quantized one matrix at a time: up_proj at each candidate width with the BF16 down_proj, and down_proj at each
candidate width with the BF16 up_proj. Each is scored on held-out tokens:

  expert error   relative RMS error of the expert's output (after its RMS norm and scale) against BF16
  branch share   the same error as a share of the layer's whole feed-forward branch output: the error power of
                 the sampled experts' routes, scaled up to all routes by route power, over the power of the
                 branch (routed sum plus shared expert)
  stream share   branch share times (what the layer's gate lets into the stream / the stream's size), squared
                 quantities: the estimated noise-to-signal power this choice adds to the residual stream

Amazon's MXFP4 experts are decoded and scored the same way. Results go to survey.json, one record a layer."""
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
import cmp_l1 as C

MODEL = "/workspace/models/Ergo-bf16"
MXDIR = "/workspace/models/Ergo-mxfp4"
OUTJ = "/workspace/logs/survey.json"
UPS = (2, 3, 4)
DOWNS = (3, 4, 5)
NPICK = 8
EPS = 0.01


def survey_layer(config, layer, idx, X, IDX, W, n_cal_tok, Q):
    H = config.hidden_size
    mlp, ex = layer.mlp, layer.mlp.experts
    NE, I = ex.up_proj.shape[0], ex.up_proj.shape[2]
    scale, eps_n = ex.post_expert_norm.weight, ex.post_expert_norm.eps
    tokpos = torch.arange(X.shape[0], device=E.DEV)
    is_cal = tokpos < n_cal_tok
    Xc, Ic, Wc = X[:n_cal_tok], IDX[:n_cal_tok], W[:n_cal_tok]
    Xh, Ih, Wh = X[n_cal_tok:], IDX[n_cal_tok:], W[n_cal_tok:]
    N = Xc.shape[0]
    cnt = torch.bincount(Ic.reshape(-1), minlength=NE)
    pick = torch.argsort(cnt)[torch.linspace(0, NE - 1, NPICK).long()].tolist()

    def yout(x, up, dn, e):
        return F.rms_norm(E.relu2(x.float() @ up) @ dn, (H,), eps=eps_n) * scale[e]

    # the whole branch on the held-out tokens: routed sum, shared expert, route power
    acc = torch.zeros(Xh.shape[0], H, dtype=torch.float32, device=E.DEV)
    route_power = torch.zeros(NE, dtype=torch.float64, device=E.DEV)
    for e in range(NE):
        hit = Ih == e
        rows = hit.any(dim=1).nonzero().flatten()
        if rows.numel() == 0:
            continue
        ww = (Wh[rows] * hit[rows]).sum(dim=1).float()
        y = yout(Xh[rows], ex.up_proj[e].float(), ex.down_proj[e].float(), e).to(E.BF16).float() * ww.unsqueeze(1)
        acc.index_add_(0, rows, y)
        route_power[e] = y.double().square().sum()
    sh = torch.cat([mlp.shared_experts(Xh[i:i + 32768]) for i in range(0, Xh.shape[0], 32768)]).float()
    branch = acc.to(E.BF16).float() + sh
    S = branch.double().square().sum().item()
    routed_share = acc.double().square().sum().item() / S
    cover = (route_power[pick].sum() / route_power.sum()).item()

    # Hessians on the calibration tokens
    acc_h = E.HAcc(H)
    acc_h.add(Xc)
    Hs = acc_h.H / N
    del acc_h
    g = torch.Generator(device="cpu").manual_seed(77 + idx)
    Xp = Xc[torch.randperm(N, generator=g)[:65536].to(E.DEV)]

    def routed(e):
        hit = Ic == e
        rows = hit.any(dim=1).nonzero().flatten()
        return rows, (Wc[rows] * hit[rows]).sum(dim=1).float()

    Hup, Hdn, cdn = [], [], []
    for e in pick:
        rows, ww = routed(e)
        B = torch.zeros(H, H, dtype=torch.float32, device=E.DEV)
        Ha = torch.zeros(I, I, dtype=torch.float32, device=E.DEV)
        up_e = ex.up_proj.data[e]
        for i in range(0, rows.numel(), 32768):
            xc = Xc[rows[i:i + 32768]]
            wc = ww[i:i + 32768].unsqueeze(1)
            xf = xc.float()
            B.addmm_((xf * wc).T, xf)
            a = E.relu2(xc @ up_e).float()
            Ha.addmm_((a * wc).T, a)
        s = ww.sum().item()
        Hup.append(B.div_(N).add_(Hs, alpha=EPS * s / N))
        a = E.relu2(Xp @ up_e).float()
        Hdn.append((a.T @ a).mul_(EPS * s / Xp.shape[0]).add_(Ha))
        cdn.append((1.0 + EPS) * s)
    del Hs, Xp

    cands = {}
    for K in UPS:
        ots, _ = Q.batch([ex.up_proj.data[e] for e in pick], [h.clone() for h in Hup], [1] * NPICK, K,
                         [f"s.up.{e}" for e in pick], idx)
        cands[f"up{K}"] = [(Q.recon(ot, H, I).float(), None) for ot in ots]
    for K in DOWNS:
        ots, _ = Q.batch([ex.down_proj.data[e] for e in pick], [h.clone() for h in Hdn], list(cdn), K,
                         [f"s.down.{e}" for e in pick], idx)
        cands[f"down{K}"] = [(None, Q.recon(ot, I, H).float()) for ot in ots]
    del Hup, Hdn
    mx = os.path.join(MXDIR, f"model-{idx + 2:05d}-of-00065.safetensors")
    t0 = time.time()
    while not os.path.exists(mx) and time.time() - t0 < 1500:
        time.sleep(10)
    if os.path.exists(mx):
        fm = safe_open(mx, framework="pt", device="cpu")
        ups = [C.mxfp4(fm, f"layers.{idx}.feed_forward.up_proj", e).T.contiguous() for e in pick]
        dns = [C.mxfp4(fm, f"layers.{idx}.feed_forward.down_proj", e).T.contiguous() for e in pick]
        cands["mxfp4"] = list(zip(ups, dns))
        cands["mxfp4_up"] = [(u, None) for u in ups]
        cands["mxfp4_down"] = [(None, d) for d in dns]

    res = {}
    stats = {c: {"num": 0.0, "den": 0.0, "pw": 0.0, "per": []} for c in cands}
    for j, e in enumerate(pick):
        hit = Ih == e
        rows = hit.any(dim=1).nonzero().flatten()
        if rows.numel() == 0:
            continue
        ww = (Wh[rows] * hit[rows]).sum(dim=1).float().unsqueeze(1)
        x = Xh[rows]
        up, dn = ex.up_proj[e].float(), ex.down_proj[e].float()
        y_ref = yout(x, up, dn, e)
        den = y_ref.double().square().sum().item()
        for c, lst in cands.items():
            u, d = lst[j]
            y = yout(x, up if u is None else u, dn if d is None else d, e)
            dlt = y - y_ref
            num = dlt.double().square().sum().item()
            st = stats[c]
            st["num"] += num
            st["den"] += den
            st["pw"] += (dlt * ww).double().square().sum().item()
            st["per"].append((num / max(den, 1e-30)) ** 0.5)
    for c, st in stats.items():
        res[c] = {"expert_err": (st["num"] / max(st["den"], 1e-30)) ** 0.5,
                  "expert_err_mean": sum(st["per"]) / max(len(st["per"]), 1),
                  "expert_err_max": max(st["per"]) if st["per"] else 0.0,
                  "branch_share": st["pw"] / max(cover, 1e-9) / S}
    info = {"routed_min": int(cnt.min()), "routed_median": int(cnt.median()), "routed_max": int(cnt.max()),
            "under_8192": int((cnt < 8192).sum()), "picked_counts": [int(cnt[e]) for e in pick],
            "route_cover": cover, "routed_share_of_branch": routed_share}
    del cands, acc, branch, sh
    torch.cuda.empty_cache()
    return res, info, S


def main():
    from transformers import AutoConfig, AutoTokenizer
    config = AutoConfig.from_pretrained(MODEL)
    config._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(MODEL)
    ck = E.Checkpoint(MODEL)
    ctx = E.Ctx(config)
    Q = E.Quant("/workspace/work_pilot")
    H = config.hidden_size
    out = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}
    with torch.inference_mode():
        cal = E.calibration_rows(MODEL, 400, 2048, config.vocab_size, 40)
        held, kinds = EV.build_rows(tok)
        ids = torch.cat([cal, held])
        R, Tn = ids.shape
        n_cal_tok = cal.shape[0] * Tn
        emb = ck.load(["tok_embeddings.weight"])["tok_embeddings.weight"]
        h = torch.empty(R, Tn, H, dtype=torch.float32, device=E.DEV)
        for b in range(0, R, 16):
            h[b:b + 16] = emb[ids[b:b + 16].to(E.DEV)].float()
        del emb
        torch.cuda.empty_cache()
        E.log(f"rows: {cal.shape[0]} calibration + {held.shape[0]} held-out")
        for idx in range(config.num_hidden_layers):
            t0 = time.time()
            T = ck.load(ck.keys(f"layers.{idx}."))
            layer, sparse = E.build_layer(config, idx, T)
            lt = config.layer_types[idx]
            branch = layer.self_attn.o_proj.weight.dtype
            X, IDX, W = [], [], []
            inj2, str2, n_el = 0.0, 0.0, 0
            for b in range(0, R, 8):
                mid = E.attn_half(layer, ctx, lt, h[b:b + 8])
                x = layer.pre_feedforward_layernorm(mid).to(branch)
                if sparse and str(idx) not in out:
                    xf = x.reshape(-1, H)
                    _, w_, i_ = layer.mlp.gate(xf)
                    X.append(xf)
                    IDX.append(i_)
                    W.append(w_)
                y = E.moe_forward(layer.mlp, x) if sparse else layer.mlp(x)
                y = layer.post_feedforward_layernorm(y.float())
                gate = layer.feedforward_residual_gate.weight.float().sigmoid()
                nxt = layer.feedforward_residual_gate(y, mid)
                if b >= cal.shape[0]:                      # held-out rows: what the gate lets in against the stream
                    inj2 += (gate * y).double().square().sum().item()
                    str2 += nxt.double().square().sum().item()
                h[b:b + 8] = nxt
            if sparse and str(idx) not in out:
                X, IDX, W = torch.cat(X), torch.cat(IDX), torch.cat(W)
                res, info, S = survey_layer(config, layer, idx, X, IDX, W, n_cal_tok, Q)
                ratio2 = inj2 / max(str2, 1e-30)
                for c in res.values():
                    c["stream_share"] = c["branch_share"] * ratio2
                out[str(idx)] = {"layer": idx, "type": lt, "inject_over_stream": ratio2 ** 0.5, **info, "cand": res}
                json.dump(out, open(OUTJ + ".tmp", "w"), indent=1)
                os.replace(OUTJ + ".tmp", OUTJ)
                line = "  ".join(f"{c} {v['expert_err']:.4f}" for c, v in res.items() if not c.startswith("mxfp4_"))
                E.log(f"layer {idx:2d} {lt[:4]} inject/stream {ratio2 ** 0.5:.3f} routed min {info['routed_min']} | expert error: {line} "
                      f"| {time.time() - t0:.0f}s")
                del X, IDX, W
            del layer, T
            torch.cuda.empty_cache()
    E.log("survey done")


if __name__ == "__main__":
    main()
