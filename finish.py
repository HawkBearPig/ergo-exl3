#!/usr/bin/env python
"""After the last layer: quantize the head on the pack's final states, write top.safetensors (embedding, final
norm, head), the config with its quantization block, the tokenizer files, the license, checksums; report the
calibration-row figures (the held-out figures come from evalpack.py)."""
import hashlib
import json
import os
import shutil
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergoq as E
import sidelock as SL

MODEL = "/workspace/models/Ergo-bf16"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/workspace/out/Ergo-EXL3-3.25bpw"
WORK = sys.argv[2] if len(sys.argv) > 2 else "/workspace/work"
RECIPE = sys.argv[3] if len(sys.argv) > 3 else "/workspace/ergo/recipe.json"


def pack_bits(recipe, kh, dense):
    """Average bits per quantized weight. `dense` gives, by layer, the width of the attention and shared-expert
    matrices (in layer 0, of the attention and the dense feed-forward)"""
    up, dn = recipe["up_bits"], recipe["down_bits"]
    e_w = 63 * 256 * 2 * 8192 * 4096
    att, sh, d0 = 10240 * 8192 + 8192 * 8192, 2 * 8192 * 8192, 2 * 8192 * 32768
    head_w = 262144 * 8192
    e_bits = sum(up[l] + dn[l] for l in range(1, len(up))) / (2 * (len(up) - 1))
    dense_bits = sum((att + (d0 if l == 0 else sh)) * dense[l] for l in range(len(dense)))
    dense_w = len(dense) * att + (len(dense) - 1) * sh + d0
    return (e_w * e_bits + dense_bits + head_w * kh) / (e_w + dense_w + head_w)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(64 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(MODEL)
    recipe = json.load(open(RECIPE))
    ck = E.Checkpoint(MODEL)
    Q = E.Quant(WORK)
    H, V, L = config.hidden_size, config.vocab_size, config.num_hidden_layers
    prog = json.load(open(os.path.join(WORK, "progress.json")))
    assert prog["next"] == L, f"layers done: {prog['next']} of {L}"
    missing = [i for i in range(L) if not os.path.exists(os.path.join(OUT, f"layer-{i:03d}.safetensors"))]
    assert not missing, f"missing layer files: {missing}"
    SL.acquire()                    # one side job on the GPU at a time: the followers wait while the head is quantized
    with torch.inference_mode():
        st = torch.load(os.path.join(WORK, "state.pt"), map_location=E.DEV)
        assert st["next"] == L
        ref, qs, ids = st["ref"].float(), st["qs"].float(), st["ids"].to(E.DEV)
        top = ck.load(["norm.weight", "output.weight", "tok_embeddings.weight"])
        nw, W, emb = top["norm.weight"].float(), top["output.weight"], top["tok_embeddings.weight"]
        acc = E.HAcc(H)
        for b in range(0, qs.shape[0], 8):
            acc.add(F.rms_norm(qs[b:b + 8], (H,), nw, config.rms_norm_eps).to(E.BF16))
        Kh = recipe["head_bits"]
        ot, perr = Q.one(W.T.contiguous(), acc.H, acc.count, Kh, "output", L)
        Wq = Q.recon(ot, H, V)
        werr = E.rel_rms(Wq.T, W)
        E.log(f"head: {Kh} bits, weight error {werr:.4f}, proxy {perr}")
        pack = {"norm.weight": top["norm.weight"].cpu()}
        E.put(pack, "output", ot)
        exact = bool(torch.equal(emb.to(E.BF16).float(), emb.float()))
        pack["tok_embeddings.weight"] = (emb.to(E.BF16) if exact else emb).cpu().contiguous()
        E.log(f"embedding: values {'are' if exact else 'are NOT'} exactly representable in bf16; stored as {pack['tok_embeddings.weight'].dtype}")
        save_file(pack, os.path.join(OUT, "top.safetensors.tmp"), metadata={"format": "pt", "head_bits": str(Kh)})
        os.replace(os.path.join(OUT, "top.safetensors.tmp"), os.path.join(OUT, "top.safetensors"))

        # Figures on the calibration rows (in-sample for the pack): text rows only
        cal_meta = prog.get("cal", {})
        n_txt = cal_meta.get("text_rows", ids.shape[0])
        tot = {"kl": [], "agree": 0.0, "nll_ref": 0.0, "nll_q": 0.0, "n": 0}
        for r in range(0, n_txt, 4):
            hr = F.rms_norm(ref[r], (H,), nw, config.rms_norm_eps).to(E.BF16)[:-1]
            hq = F.rms_norm(qs[r], (H,), nw, config.rms_norm_eps).to(E.BF16)[:-1]
            tgt = ids[r, 1:]
            for i in range(0, hr.shape[0], 512):
                lr = F.log_softmax(hr[i:i + 512].float() @ W.float().T, dim=-1)
                lq = F.log_softmax(hq[i:i + 512].float() @ Wq.float(), dim=-1)
                t = tgt[i:i + 512]
                tot["kl"].append((lr.exp() * (lr - lq)).sum(-1))
                tot["agree"] += (lr.argmax(-1) == lq.argmax(-1)).float().sum().item()
                tot["nll_ref"] += -lr.gather(1, t[:, None]).sum().item()
                tot["nll_q"] += -lq.gather(1, t[:, None]).sum().item()
                tot["n"] += t.numel()
        n = tot["n"]
        kl = torch.cat(tot["kl"])
        srt = kl.sort().values
        med, mean, p99 = E.tok_err(qs[:n_txt], ref[:n_txt])
        cal = {"tokens": n, "kl": kl.mean().item(), "kl_median": kl.median().item(), "kl_trim99": srt[:int(0.99 * n)].mean().item(),
               "top1_agreement": tot["agree"] / n, "final_stream_error_median": med, "final_stream_error_mean": mean,
               "final_stream_error_p99": p99,
               "ppl_bf16": float(torch.tensor(tot["nll_ref"] / n).exp()), "ppl_pack": float(torch.tensor(tot["nll_q"] / n).exp()),
               }
        E.log("calibration rows (in-sample): " + json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in cal.items()}))
        try:
            del st, ref, qs, top, W, emb, acc, ot, Wq, pack, kl, srt, hr, hq, lr, lq, tot
        except NameError:
            pass
        torch.cuda.empty_cache()
    SL.release()                    # the rest is files and checksums

    # Files beside the weights
    cfg = json.load(open(os.path.join(MODEL, "config.json")))
    reports = prog["reports"]
    # the dense width each layer was actually written with (reused layers keep the width of the pack they came from)
    rd = recipe["dense_bits"]                          # one width, or a list with a width for every layer
    dense = [r.get("bits", {}).get("attention.wqkv", rd[i] if isinstance(rd, list) else rd) for i, r in enumerate(reports)]
    assert len(dense) == L and [r["layer"] for r in reports] == list(range(L))
    cfg["quantization_config"] = {
        "quant_method": "exl3", "codebook": "mul1", "layout": "ergoq-1",
        # the average goes under `bits_per_weight`: Hugging Face reads a `bits` key as an integer
        "bits_per_weight": round(pack_bits(recipe, Kh, dense), 4), "head_bits": Kh,
        "widths": {"dense": dense[0] if len(set(dense)) == 1 else dense, "head": Kh, "expert_up": recipe["up_bits"],
                   "expert_down": recipe["down_bits"]},
        "source": "Amazon-FMR/Ergo-bf16", "quantizer": "exllamav3 b1adc573 (quantize_exl3 as a library), ergoq driver",
        "calibration": {**prog.get("cal", {"rows": int(ids.shape[0]), "cols": int(ids.shape[1])}), "affinity_eps": 0.01},
        "tensors": "layer-NNN.safetensors: <checkpoint key without .weight>.{trellis,suh,svh,mul1}; experts as "
                   "layers.N.feed_forward.{up_proj,down_proj}.<expert>.*; every matrix is (in, out); other tensors as in the checkpoint",
    }
    json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=2)
    for fn in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "LICENSE.md"):
        if os.path.exists(os.path.join(MODEL, fn)):
            shutil.copy2(os.path.join(MODEL, fn), os.path.join(OUT, fn))
    json.dump({"layers": reports, "calibration_rows": cal, "head": {"bits": Kh, "weight_error": werr}},
              open(os.path.join(OUT, "quantization_report.json"), "w"), indent=1)
    files = sorted(f for f in os.listdir(OUT) if not f.endswith(".tmp") and f != "SHA256SUMS")
    size = 0
    with open(os.path.join(OUT, "SHA256SUMS.tmp"), "w") as f:      # under its final name only once complete
        for fn in files:
            p = os.path.join(OUT, fn)
            size += os.path.getsize(p)
            f.write(f"{sha256(p)}  {fn}\n")
    os.replace(os.path.join(OUT, "SHA256SUMS.tmp"), os.path.join(OUT, "SHA256SUMS"))
    E.log(f"pack: {len(files)} files, {size / 1e9:.1f} GB ({size / 2**30:.1f} GiB), checksums written")
    E.log("finish done")


if __name__ == "__main__":
    main()
