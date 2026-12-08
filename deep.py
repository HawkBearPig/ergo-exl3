#!/usr/bin/env python
"""The 2-bit up_proj question at depth. BF16 states of the calibration rows and of held-out rows are carried to
each requested layer; there, 16 experts spanning the range of routed-token counts are quantized in several
(up bits, down bits) combinations and with several calibration sets, and each expert's output error against BF16
is scored on the held-out tokens the router sends it.

Calibration sets: A = the run's own 400 rows (40 chat + 360 standard); B = the 360 standard rows only (no chat
format); D = every other row of A (200 rows)."""
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergoq as E
import evalpack as EV

MODEL = "/workspace/models/Ergo-bf16"
DEPTHS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "20,40,60").split(",")]
NPICK = int(sys.argv[2]) if len(sys.argv) > 2 else 16
PLAN = sys.argv[3] if len(sys.argv) > 3 else ""       # e.g. "2-4,3-3,3-4": up-down bit pairs on set A
OUTJ = sys.argv[4] if len(sys.argv) > 4 else "deep"
EPS = 0.01
KINDS = ["code", "technical", "prose", "chat", "tools"]


def pilot(config, layer, idx, lt, ctx, Q, h, n_cal, kinds, plan, out):
    H = config.hidden_size
    X, IDX, W = [], [], []
    for b in range(0, h.shape[0], 8):
        m = E.attn_half(layer, ctx, lt, h[b:b + 8].to(E.DEV))
        x = layer.pre_feedforward_layernorm(m).to(E.BF16).reshape(-1, H)
        _, w_, i_ = layer.mlp.gate(x)
        X.append(x)
        IDX.append(i_)
        W.append(w_)
    X, IDX, W = torch.cat(X), torch.cat(IDX), torch.cat(W)
    row = torch.arange(X.shape[0], device=E.DEV) // h.shape[1]
    # calibration rows: [0, 40) synthetic chat with tool calls, [40, 140) chat rows from instruction data,
    # [140, n_cal) exllamav3's standard mix
    std = (row >= 140) & (row < n_cal)
    a = (row < 40) | std
    sets = {"A": a, "B": std, "N": (row >= 40) & (row < n_cal), "D": a & (row % 2 == 0), "Q": a & (row % 4 == 0)}
    held = row >= n_cal
    kid = torch.tensor([KINDS.index(k) for k in kinds], device=E.DEV)[(row - n_cal).clamp_min(0)]
    ex = layer.mlp.experts
    NE, I = ex.up_proj.shape[0], ex.up_proj.shape[2]
    scale, eps_n = ex.post_expert_norm.weight, ex.post_expert_norm.eps
    cntA = torch.bincount(IDX[sets["A"]].reshape(-1), minlength=NE)
    pick = torch.argsort(cntA)[torch.linspace(0, NE - 1, NPICK).long()].tolist()
    E.log(f"layer {idx}: routed calibration tokens an expert: min {int(cntA.min())} median {int(cntA.median())} "
          f"max {int(cntA.max())}; experts under 8192 tokens: {int((cntA < 8192).sum())} of {NE}; picked counts "
          f"{[int(cntA[e]) for e in pick]}")

    def yout(x, up, dn, e):
        a = E.relu2(x.float() @ up)
        return a, F.rms_norm(a @ dn, (H,), eps=eps_n) * scale[e]

    upq, res = {}, {}
    for sname in sorted({s for s, _, _ in plan}):
        mask = sets[sname]
        Xs, Is, Ws = X[mask], IDX[mask], W[mask]
        N = Xs.shape[0]
        acc = E.HAcc(H)
        acc.add(Xs)
        Hs = acc.H / N
        del acc
        g = torch.Generator(device="cpu").manual_seed(99 + idx)
        Xp = Xs[torch.randperm(N, generator=g)[:65536].to(E.DEV)]

        def routed(e):
            hit = Is == e
            rows = hit.any(dim=1).nonzero().flatten()
            return rows, (Ws[rows] * hit[rows]).sum(dim=1).float()

        for ku in sorted({u for s, u, _ in plan if s == sname}):
            Hl = []
            for e in pick:
                rows, ww = routed(e)
                B = torch.zeros(H, H, dtype=torch.float32, device=E.DEV)
                for i in range(0, rows.numel(), 32768):
                    xc = Xs[rows[i:i + 32768]].float()
                    B.addmm_((xc * ww[i:i + 32768].unsqueeze(1)).T, xc)
                pm = ww.sum().item() / N
                Hl.append(B.div_(N).add_(Hs, alpha=EPS * pm))
            ots, _ = Q.batch([ex.up_proj.data[e] for e in pick], Hl, [1] * NPICK, ku, [f"up.{e}" for e in pick], idx)
            del Hl
            upq[(sname, ku)] = [Q.recon(ot, H, I) for ot in ots]
            for kd in sorted({d for s, u, d in plan if s == sname and u == ku}):
                Hl, cl = [], []
                for j, e in enumerate(pick):
                    rows, ww = routed(e)
                    up_e = upq[(sname, ku)][j].to(E.BF16)
                    Ha = torch.zeros(I, I, dtype=torch.float32, device=E.DEV)
                    for i in range(0, rows.numel(), 32768):
                        a = E.relu2(Xs[rows[i:i + 32768]] @ up_e).float()
                        Ha.addmm_((a * ww[i:i + 32768].unsqueeze(1)).T, a)
                    a = E.relu2(Xp @ up_e).float()
                    s = ww.sum().item()
                    Hl.append((a.T @ a).mul_(EPS * s / Xp.shape[0]).add_(Ha))
                    cl.append((1.0 + EPS) * s)
                ots, _ = Q.batch([ex.down_proj.data[e] for e in pick], Hl, cl, kd, [f"down.{e}" for e in pick], idx)
                del Hl
                dnq = [Q.recon(ot, I, H) for ot in ots]
                # score on held-out tokens
                num = torch.zeros(NPICK, len(KINDS) + 1, dtype=torch.float64)
                den = torch.zeros(NPICK, len(KINDS) + 1, dtype=torch.float64)
                an = torch.zeros(NPICK, dtype=torch.float64)
                ad = torch.zeros(NPICK, dtype=torch.float64)
                for j, e in enumerate(pick):
                    rows = ((IDX == e).any(dim=1) & held).nonzero().flatten()
                    if rows.numel() == 0:
                        continue
                    x, kk = X[rows], kid[rows]
                    a_ref, y_ref = yout(x, ex.up_proj[e].float(), ex.down_proj[e].float(), e)
                    a, y = yout(x, upq[(sname, ku)][j].float(), dnq[j].float(), e)
                    an[j], ad[j] = (a - a_ref).double().square().sum().item(), a_ref.double().square().sum().item()
                    for k in range(len(KINDS) + 1):
                        m = (kk == k) if k < len(KINDS) else torch.ones_like(kk, dtype=torch.bool)
                        if m.any():
                            num[j, k] = (y[m] - y_ref[m]).double().square().sum().item()
                            den[j, k] = y_ref[m].double().square().sum().item()
                per = (num[:, -1] / den[:, -1].clamp_min(1e-30)).sqrt()
                r = {"layer": idx, "cal": sname, "up": ku, "down": kd, "bits": (ku + kd) / 2,
                     "mean": per.mean().item(), "max": per.max().item(),
                     "pooled": (num[:, -1].sum() / den[:, -1].sum()).sqrt().item(),
                     "activation": (an.sum() / ad.sum().clamp_min(1e-30)).sqrt().item(),
                     **{k: (num[:, i].sum() / den[:, i].sum().clamp_min(1e-30)).sqrt().item() for i, k in enumerate(KINDS)},
                     "per_expert": [round(v, 4) for v in per.tolist()]}
                res[(sname, ku, kd)] = r
                out.append(r)
                E.log(f"layer {idx} cal {sname} up{ku} down{kd} ({r['bits']:.1f} bits): expert output error mean {r['mean']:.4f} "
                      f"max {r['max']:.4f} | code {r['code']:.4f} technical {r['technical']:.4f} prose {r['prose']:.4f} "
                      f"chat {r['chat']:.4f} tools {r['tools']:.4f} | activation {r['activation']:.4f}")
                del dnq
        del Xs, Is, Ws, Xp, Hs
        torch.cuda.empty_cache()
    key = next(k for k in res if k[0] == "A")
    E.log(f"layer {idx} per expert, {key}: " + " ".join(f"{int(cntA[e])}:{v:.3f}" for e, v in zip(pick, res[key]["per_expert"])))
    del X, IDX, W, upq
    torch.cuda.empty_cache()


def main():
    from transformers import AutoConfig, AutoTokenizer
    config = AutoConfig.from_pretrained(MODEL)
    config._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(MODEL)
    ck = E.Checkpoint(MODEL)
    ctx = E.Ctx(config)
    Q = E.Quant("/workspace/work_pilot")
    recipe = json.load(open("/workspace/ergo/recipe.json"))
    out = []
    with torch.inference_mode():
        cal = E.calibration_rows(MODEL, 500, 2048, config.vocab_size, 40, 100)
        held, kinds = EV.build_rows(tok)
        ids = torch.cat([cal, held])
        emb = ck.load(["tok_embeddings.weight"])["tok_embeddings.weight"]
        h = torch.empty(ids.shape[0], ids.shape[1], config.hidden_size, dtype=torch.float32, device=E.DEV)
        for b in range(0, ids.shape[0], 16):
            h[b:b + 16] = emb[ids[b:b + 16].to(E.DEV)].float()
        del emb
        torch.cuda.empty_cache()
        E.log(f"rows: {cal.shape[0]} calibration + {held.shape[0]} held-out; depths {DEPTHS}")
        for idx in range(max(DEPTHS) + 1):
            T = ck.load(ck.keys(f"layers.{idx}."))
            layer, sparse = E.build_layer(config, idx, T)
            lt = config.layer_types[idx]
            if idx in DEPTHS:
                kd = recipe["down_bits"][idx]
                # the recipe's combination and its neighbours on set A; the recipe's combination on B and D
                plan = [("A", 2, kd), ("A", 3, kd), ("A", 3, kd - 1), ("A", 2, kd - 1), ("A", 3, 3), ("B", 2, kd), ("D", 2, kd)]
                if idx != DEPTHS[0]:
                    plan = [p for p in plan if p[0] == "A"]
                if PLAN:
                    plan = [tuple([q[0]] + [int(v) for v in q[1:]]) if len(q) == 3 else ("A", int(q[0]), int(q[1]))
                            for q in (p.split("-") for p in PLAN.split(","))]
                pilot(config, layer, idx, lt, ctx, Q, h, cal.shape[0], kinds, sorted(set(plan)), out)
                json.dump(out, open(f"/workspace/logs/{OUTJ}.json", "w"), indent=1)
            for b in range(0, h.shape[0], 8):
                h[b:b + 8] = E.ffn_half(layer, sparse, E.attn_half(layer, ctx, lt, h[b:b + 8]))
            del layer, T
            torch.cuda.empty_cache()
    E.log("deep done")


if __name__ == "__main__":
    main()
