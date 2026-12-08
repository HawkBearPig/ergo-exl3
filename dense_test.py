#!/usr/bin/env python
"""What the dense matrices cost at 6, 5 and 4 bits, in isolation.

The dense matrices are attention (wqkv, wo), the shared expert (up, down), layer 0's feed-forward and the head:
2 % of the pack's bytes, but nearly half of what a decoded token reads. Here the routed experts stay BF16 and
only the dense matrices are quantized, one variant per bit width, each calibrated like a real pack: every
Hessian is captured on that variant's own stream (the states behind its already quantized layers), attention
first, then the shared expert's up, then its down on the quantized up's activations.

Each variant carries the held-out rows of evalpack.py through the model. Reported against BF16: the per-token
stream error by depth, and at the end KL (mean, median token, without the top 1 %), top-1 agreement and
perplexity by kind of text, with the head quantized at the variant's width and with the BF16 head.

Usage: dense_test.py [calibration rows] [last layer] [widths, e.g. 6,5,4] [held-out rows limit]"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergoq as E
import evalpack as EV

MODEL = "/workspace/models/Ergo-bf16"
ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 144
LAST = int(sys.argv[2]) if len(sys.argv) > 2 else 63
KS = [int(k) for k in (sys.argv[3] if len(sys.argv) > 3 else "6,5,4").split(",")]
HELD_LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else 0
OUTJ = "/workspace/logs/dense_test.json" if LAST == 63 and not HELD_LIMIT else "/workspace/logs/dense_test_smoke.json"
BS = 8


def main():
    from transformers import AutoConfig, AutoTokenizer
    config = AutoConfig.from_pretrained(MODEL)
    config._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(MODEL)
    ck = E.Checkpoint(MODEL)
    ctx = E.Ctx(config)
    Q = E.Quant("/workspace/work_pilot")
    H, L = config.hidden_size, config.num_hidden_layers
    with torch.inference_mode():
        n_tool, n_nat = max(2, ROWS // 9), int(ROWS * 0.39)
        cal = E.calibration_rows(MODEL, ROWS, 2048, config.vocab_size, n_tool, n_nat)
        held, kinds = EV.build_rows(tok)
        if HELD_LIMIT:
            keep = list(range(0, held.shape[0], max(1, held.shape[0] // HELD_LIMIT)))[:HELD_LIMIT]
            held, kinds = held[keep], [kinds[i] for i in keep]
        emb = ck.load(["tok_embeddings.weight"])["tok_embeddings.weight"]
        ref = emb[held.to(E.DEV)].float()
        hs = {K: ref.clone() for K in KS}
        c0 = emb[cal.to(E.DEV)].float().cpu()
        cs = {K: c0.clone() for K in KS}
        del emb, c0
        R = cal.shape[0]
        E.log(f"calibration {tuple(cal.shape)} ({n_tool} tool-call rows, {n_nat} chat rows, {ROWS - n_tool - n_nat} standard mix); "
              f"held-out {tuple(held.shape)}; widths {KS}")
        hist = []
        for idx in range(LAST + 1):
            t0 = time.time()
            T = ck.load(ck.keys(f"layers.{idx}."))
            layer, sparse = E.build_layer(config, idx, T)
            lt = config.layer_types[idx]
            branch = layer.self_attn.o_proj.weight.dtype
            for b in range(0, ref.shape[0], BS):
                ref[b:b + BS] = E.ffn_half(layer, sparse, E.attn_half(layer, ctx, lt, ref[b:b + BS]))
            att = layer.self_attn
            mods = {"attention.wqkv": att.qkv_proj, "attention.wo": att.o_proj}
            if sparse:
                mods.update({"shared_up": layer.mlp.shared_experts.up_proj, "shared_down": layer.mlp.shared_experts.down_proj})
            else:
                mods.update({"ffn_up": layer.mlp.up_proj, "ffn_down": layer.mlp.down_proj})
            orig = {n: m.weight.data for n, m in mods.items()}
            rec = {"layer": idx, "type": lt}

            def quant(name, acc, K):
                lin = mods[name]
                w = orig[name]
                ot, _ = Q.one(w.T.contiguous(), acc.H, acc.count, K, f"dense.{idx}.{name}", idx)
                wq = Q.recon(ot, w.shape[1], w.shape[0])
                lin.weight.data = wq.T.contiguous().to(w.dtype)
                return E.rel_rms(wq.T, w)

            for K in KS:
                for n, m in mods.items():
                    m.weight.data = orig[n]
                werr = {}
                h_qkv, h_o = E.HAcc(H), E.HAcc(att.o_proj.in_features)
                hooks = [att.qkv_proj.register_forward_pre_hook(lambda m, a: h_qkv.add(a[0])),
                         att.o_proj.register_forward_pre_hook(lambda m, a: h_o.add(a[0]))]
                for b in range(0, R, BS):
                    E.attn_half(layer, ctx, lt, cs[K][b:b + BS].to(E.DEV))
                for hk in hooks:
                    hk.remove()
                werr["attention.wqkv"] = quant("attention.wqkv", h_qkv, K)
                werr["attention.wo"] = quant("attention.wo", h_o, K)
                del h_qkv, h_o
                X = []
                for b in range(0, R, BS):
                    mid = E.attn_half(layer, ctx, lt, cs[K][b:b + BS].to(E.DEV))
                    X.append(layer.pre_feedforward_layernorm(mid).to(branch).reshape(-1, H))
                    cs[K][b:b + BS] = mid.cpu()
                up_name, dn_name = ("shared_up", "shared_down") if sparse else ("ffn_up", "ffn_down")
                acc = E.HAcc(H)
                for x in X:
                    acc.add(x)
                werr[up_name] = quant(up_name, acc, K)
                acc = E.HAcc(mods[dn_name].in_features)
                for x in X:
                    for i in range(0, x.shape[0], 8192):
                        acc.add(E.relu2(mods[up_name](x[i:i + 8192])))
                werr[dn_name] = quant(dn_name, acc, K)
                del acc, X
                for b in range(0, R, BS):
                    mid = cs[K][b:b + BS].to(E.DEV)
                    x = layer.pre_feedforward_layernorm(mid).to(branch)
                    y = E.moe_forward(layer.mlp, x) if sparse else layer.mlp(x)
                    cs[K][b:b + BS] = layer.feedforward_residual_gate(layer.post_feedforward_layernorm(y.float()), mid).cpu()
                for b in range(0, ref.shape[0], BS):
                    hs[K][b:b + BS] = E.ffn_half(layer, sparse, E.attn_half(layer, ctx, lt, hs[K][b:b + BS]))
                med, mean, p99 = E.tok_err(hs[K], ref)
                rec[str(K)] = {"werr": werr, "stream_median": med, "stream_mean": mean, "stream_p99": p99}
            hist.append(rec)
            E.log(f"layer {idx:2d} {lt[:4]} per-token stream error against BF16 (median): " +
                  "  ".join(f"{K} bits {rec[str(K)]['stream_median']:.4f}" for K in KS) + " | weight error " +
                  "  ".join(f"{K}: {sum(rec[str(K)]['werr'].values()) / 4:.4f}" for K in KS) + f" | {time.time() - t0:.0f}s")
            json.dump({"layers": hist}, open(OUTJ, "w"), indent=1)
            del layer, T, orig, mods
            torch.cuda.empty_cache()
        if LAST < L - 1:
            E.log("stopped before the head (smoke run)")
            return
        top = ck.load(["norm.weight", "output.weight"])
        nw, W = top["norm.weight"].float(), top["output.weight"]
        Wq, head_err = {}, {}
        for K in KS:
            acc = E.HAcc(H)
            for b in range(0, R, BS):
                acc.add(F.rms_norm(cs[K][b:b + BS].to(E.DEV), (H,), nw, config.rms_norm_eps).to(E.BF16))
            ot, _ = Q.one(W.T.contiguous(), acc.H, acc.count, K, "dense.output", L)
            Wq[K] = Q.recon(ot, H, W.shape[0])
            head_err[K] = E.rel_rms(Wq[K].T, W)
            del acc
        E.log("head weight error: " + "  ".join(f"{K} bits {head_err[K]:.4f}" for K in KS))
        ids = held.to(E.DEV)
        variants = [f"{K} bits" for K in KS] + [f"{K} bits, BF16 head" for K in KS]
        stats = {v: tuple({k: [] for k in EV.ALL_KINDS if k in kinds} for _ in range(4)) for v in variants}
        Wf = W.float()
        Wqf = {K: Wq[K].float() for K in KS}
        for r in range(ids.shape[0]):
            tgt = ids[r, 1:]
            hr = F.rms_norm(ref[r].float(), (H,), nw, config.rms_norm_eps).to(E.BF16)[:-1]
            hq = {K: F.rms_norm(hs[K][r].float(), (H,), nw, config.rms_norm_eps).to(E.BF16)[:-1] for K in KS}
            for i in range(0, hr.shape[0], 512):
                lr = F.log_softmax(hr[i:i + 512].float() @ Wf.T, dim=-1)
                t = tgt[i:i + 512]
                for K in KS:
                    for v, lq in ((f"{K} bits", F.log_softmax(hq[K][i:i + 512].float() @ Wqf[K], dim=-1)),
                                  (f"{K} bits, BF16 head", F.log_softmax(hq[K][i:i + 512].float() @ Wf.T, dim=-1))):
                        kl_k, ag_k, nr_k, nq_k = stats[v]
                        k = kinds[r]
                        kl_k[k].append((lr.exp() * (lr - lq)).sum(-1))
                        ag_k[k].append((lr.argmax(-1) == lq.argmax(-1)).float())
                        nr_k[k].append(-lr.gather(1, t[:, None]).squeeze(1))
                        nq_k[k].append(-lq.gather(1, t[:, None]).squeeze(1))
        cat = lambda d: {k: torch.cat(v) for k, v in d.items()}
        final = {}
        for v in variants:
            final[v] = EV.kl_report(*(cat(d) for d in stats[v]))
            for k in ("natural text", "chat", "tools", "all"):
                r = final[v][k]
                E.log(f"dense at {v:<20} {k:>12}: KL mean {r['kl']:.5f} median {r['kl_median']:.2e} without top 1 % {r['kl_trim99']:.5f}  "
                      f"top-1 agreement {100 * r['top1_agreement']:.2f} %  perplexity BF16 {r['ppl_bf16']:.4f} variant {r['ppl_pack']:.4f}")
        json.dump({"layers": hist, "final": final, "head_weight_error": {str(k): v for k, v in head_err.items()},
                   "calibration_rows": ROWS}, open(OUTJ, "w"), indent=1)
    E.log("dense test done")


if __name__ == "__main__":
    main()
