#!/usr/bin/env python
"""Reference check: the BF16 model through ergoq's layer-by-layer forward on real text; next-token loss and
top-1 accuracy say whether the forward (masks, rotary tables, routing, gates) is the model's. Also prints each
layer's residual gates, the static part of how much a layer's branch (and its quantization noise) enters the
stream."""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergoq as E

MODEL = "/workspace/models/Ergo-bf16"
CAL = "/workspace/exllamav3/exllamav3/conversion/standard_cal_data"
T = int(sys.argv[1]) if len(sys.argv) > 1 else 1024


def main():
    from transformers import AutoConfig, AutoTokenizer
    config = AutoConfig.from_pretrained(MODEL)
    config._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows, names = [], []
    for fn, off in (("wiki.utf8", 2000), ("wiki.utf8", 400000), ("code.utf8", 1000), ("code.utf8", 500000),
                    ("technical.utf8", 1000), ("c4.utf8", 5000)):
        text = open(os.path.join(CAL, fn), encoding="utf8").read()[off:off + 12 * T]
        ids = [tok.bos_token_id] + tok.encode(text, add_special_tokens=False)
        assert len(ids) >= T, (fn, len(ids))
        rows.append(ids[:T])
        names.append(f"{fn}@{off}")
    ids = torch.tensor(rows, dtype=torch.long, device=E.DEV)
    ck = E.Checkpoint(MODEL)
    ctx = E.Ctx(config)
    gates = []
    with torch.inference_mode():
        h = ck.load(["tok_embeddings.weight"])["tok_embeddings.weight"][ids].float()
        t0 = time.time()
        for idx in range(config.num_hidden_layers):
            p = f"layers.{idx}."
            Tn = ck.load(ck.keys(p))
            layer, sparse = E.build_layer(config, idx, Tn)
            h = E.ffn_half(layer, sparse, E.attn_half(layer, ctx, config.layer_types[idx], h))
            ga = torch.sigmoid(Tn[p + "post_attention_residual.scale"].float())
            gf = torch.sigmoid(Tn[p + "post_ffn_residual.scale"].float())
            wf = Tn[p + "post_ffn_norm.weight"].float()
            wa = Tn[p + "post_attention_norm.weight"].float()
            g = {"layer": idx, "type": config.layer_types[idx][:4],
                 "attn_gate_rms": ga.square().mean().sqrt().item(), "ffn_gate_rms": gf.square().mean().sqrt().item(),
                 "attn_inject_rms": (ga * wa).square().mean().sqrt().item(),
                 "ffn_inject_rms": (gf * wf).square().mean().sqrt().item(),
                 "stream_rms": h.square().mean().sqrt().item(), "finite": bool(torch.isfinite(h).all())}
            gates.append(g)
            E.log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in g.items()}),
                  f"{time.time() - t0:.0f}s")
            del layer, Tn
            torch.cuda.empty_cache()
        top = ck.load(["norm.weight", "output.weight"])
        hn = F.rms_norm(h.float(), (h.shape[-1],), top["norm.weight"].float(), config.rms_norm_eps).to(E.BF16)
        W = top["output.weight"]
        res = []
        for r in range(ids.shape[0]):
            logits = (hn[r, :-1].float() @ W.float().T)
            tgt = ids[r, 1:]
            loss = F.cross_entropy(logits, tgt, reduction="none")
            acc = (logits.argmax(-1) == tgt).float()
            half = loss.shape[0] // 2
            res.append({"row": names[r], "loss": loss.mean().item(), "ppl": loss.mean().exp().item(),
                        "top1": acc.mean().item(), "loss_2nd_half": loss[half:].mean().item(),
                        "top1_2nd_half": acc[half:].mean().item()})
            E.log(json.dumps(res[-1]))
        E.log("decoded greedy next tokens, row 0 tail:", repr(tok.decode(logits[-24:].argmax(-1).tolist())))
        E.log("actual text, row 0 tail:             ", repr(tok.decode(ids[0, -24:].tolist())))
    json.dump({"gates": gates, "rows": res}, open("/workspace/logs/refcheck.json", "w"), indent=1)
    E.log("refcheck done")


if __name__ == "__main__":
    main()
