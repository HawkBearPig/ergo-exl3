#!/usr/bin/env python
"""Held-out evaluation of one model against the BF16 model, on text the calibration never saw.

Usage: evalpack.py <pack directory>    an EXL3 pack. Follows its layer files, so it can run beside the build
       evalpack.py mxfp4               Amazon's 4-bit release (MXFP4 routed experts, the rest BF16)

Each run stands alone. It carries the BF16 states and the model's states of the same rows through every layer
and needs no other pack and no other run. Run it once for MXFP4 and once for a pack, then evaltable.py puts the
two side by side.

Rows, 2,048 tokens each:
  code, technical, prose   slices of source files, an RFC and two novels under /workspace/eval_text
  chat                     96 sessions built from held-out items of the instruction sets
  tools                    24 synthetic sessions with tool calls, filled from the held-out files

Figures:
  After every layer, the per-token error of the hidden state against BF16, over the rows the measurement
  scripts share (build_rows: the plain rows and the first 12 chat and 4 tool-call sessions).
  At the end, KL to BF16, top-1 agreement with BF16 and perplexity by kind of text. On chat-format rows only the
  tokens the assistant writes count (its reasoning, replies and tool calls). The model never generates the
  template tokens or the user's text, and BF16 itself cannot predict the former.

Results: /workspace/logs/eval_<name>.json, the per-token arrays in eval_<name>.pt and the run's state in
/workspace/work_eval_<name>, where <name> is mxfp4 or the pack directory's name."""
import hashlib
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergoq as E
import sidelock as SL

ROOT = "/workspace"
MODEL = f"{ROOT}/models/Ergo-bf16"
MXFP4 = f"{ROOT}/models/Ergo-mxfp4"
TXT = f"{ROOT}/eval_text"
CHAT = f"{ROOT}/chat_data"
LOGS = f"{ROOT}/logs"
COLS = 2048
BS = 8
KINDS = {"code": ["base_events.py", "core.c", "vec_mod.rs", "scanner.ts"], "technical": ["rfc9110.txt"],
         "prose": ["pg1342.txt", "pg2701.txt"]}
ALL_KINDS = ["code", "technical", "prose", "chat", "tools"]
N_CHAT, N_TOOLS = 96, 24                 # sessions an evaluation scores
SHARED = (12, 4)                         # of those, the first sessions that build_rows() gives by default
ASSISTANT = ("reasoning", "reply", "tool call")
PARTS = ("trellis", "suh", "svh", "mul1")
E2M1 = [0, .5, 1, 1.5, 2, 3, 4, 6]       # the eight magnitudes of an MXFP4 value


def build_rows(tok, n_chat=SHARED[0], n_tools=SHARED[1]):
    """(rows, kinds): the plain rows, then n_chat chat sessions, then n_tools tool-call sessions. The session
    builders draw their rows in order from a seeded generator, so a longer list starts with the shorter one and
    every caller scores the same first rows"""
    rows, kinds = [], []
    for kind, files in KINDS.items():
        for fn in files:
            t = tok.encode(open(os.path.join(TXT, fn), encoding="utf8", errors="ignore").read()[:600000],
                           add_special_tokens=False)
            n = 4 if kind == "code" else 6
            for i in range(n):
                a = int(i * (len(t) - COLS) / n)
                rows.append([tok.bos_token_id] + t[a:a + COLS - 1] if i % 2 == 0 else t[a:a + COLS])
                kinds.append(kind)
    chat = E.natural_chat_rows(tok, n_chat, COLS, CHAT, held=True)
    rows += chat.tolist()
    kinds += ["chat"] * chat.shape[0]
    # synthetic chat rows with tool calls, filled from the held-out files
    src = os.path.join(TXT, "chatsrc")
    os.makedirs(src, exist_ok=True)
    for name, kind in (("code", "code"), ("technical", "technical"), ("wiki", "prose")):
        with open(os.path.join(src, name + ".utf8"), "w", encoding="utf8") as f:
            for fn in KINDS[kind]:
                f.write(open(os.path.join(TXT, fn), encoding="utf8", errors="ignore").read()[:600000])
    tools = E.chat_rows(tok, n_tools, COLS, src, seed=99)
    rows += tools.tolist()
    kinds += ["tools"] * tools.shape[0]
    assert all(len(r) == COLS for r in rows)
    return torch.tensor(rows, dtype=torch.long), kinds


def shared_rows(kinds):
    """Indices, within a longer list of rows, of the rows build_rows() gives by default"""
    cap = {"chat": SHARED[0], "tools": SHARED[1]}
    seen, keep = dict.fromkeys(cap, 0), []
    for i, k in enumerate(kinds):
        if k in cap:
            seen[k] += 1
            if seen[k] > cap[k]:
                continue
        keep.append(i)
    return keep


def segments(tok, row):
    """For each position of a chat-format row: what kind of token it is"""
    ctrl = {n: tok.convert_tokens_to_ids(f"<ctrl{n}>") for n in (0, 1, 2, 3, 4, 100)}
    inv = {v: k for k, v in ctrl.items()}
    out, role, seg = [], None, "input"
    for i, t in enumerate(row):
        if t in inv:
            n = inv[t]
            if n == 0:
                back = tok.decode(row[max(0, i - 4):i])
                role = next((r for r in ("CodeExecutor", "Assistant", "System", "User") if back.rstrip().endswith(r)), role)
                seg = "reply" if role == "Assistant" else "input"
            elif n == 1:
                seg = "reasoning"
            elif n == 2:
                seg = "reply"
            elif n == 3:
                seg = "tool call"
            elif n in (4, 100):
                seg = "between turns"
            out.append("format token")
        else:
            out.append(seg)
    # the role label and newline before each <ctrl0> are format too
    for i, t in enumerate(row):
        if t == ctrl[0]:
            j = i - 1
            while j >= 0 and out[j] == "between turns":
                out[j] = "format token"
                j -= 1
    return ["format token" if s == "between turns" else s for s in out]


def install_mxfp4(param, f, name):
    """Overwrites a layer's expert stack [E, in, out] with Amazon's MXFP4 values, a few experts at a time, so
    no second copy of the stack is held. MXFP4 stores [E, out, in / 2] bytes of two 4-bit codes, the low one
    first, and one power-of-two scale for every 32 inputs. Its values are exact in BF16"""
    q, s = f.get_tensor(name), f.get_tensor(name + "_scale")
    lut = torch.tensor(E2M1 + [-v for v in E2M1], dtype=torch.float32, device=E.DEV)   # codes 8 to 15: sign bit set
    pow2 = torch.tensor([2.0 ** (i - 127) for i in range(256)], dtype=torch.float32, device=E.DEV)
    for i in range(0, q.shape[0], 8):
        qq = q[i:i + 8].to(E.DEV)
        v = lut[torch.stack([qq & 15, qq >> 4], dim=-1).flatten(-2).long()]
        v *= pow2[s[i:i + 8].to(E.DEV).long()].repeat_interleave(v.shape[-1] // s.shape[-1], dim=-1)
        param.data[i:i + 8] = v.transpose(1, 2).to(param.dtype)


def kl_report(kl_by_kind, agree_by_kind, nll_ref, nll_q):
    """kl_by_kind: {kind: 1-D tensor of per-token KL}"""
    res = {}
    names = list(kl_by_kind) + ["natural text", "all"]
    for k in names:
        ks = [k] if k in kl_by_kind else [x for x in kl_by_kind if (k == "all" or x in ("code", "technical", "prose"))]
        kl = torch.cat([kl_by_kind[x] for x in ks])
        ag = torch.cat([agree_by_kind[x] for x in ks])
        srt = kl.sort().values
        n = kl.numel()
        res[k] = {"tokens": n, "kl": kl.mean().item(), "kl_median": kl.median().item(),
                  "kl_trim99": srt[:int(0.99 * n)].mean().item(), "top1pct_share": (srt[int(0.99 * n):].sum() / kl.sum()).item(),
                  "top1_agreement": ag.mean().item(),
                  "ppl_bf16": float(torch.exp(torch.cat([nll_ref[x] for x in ks]).mean())),
                  "ppl_pack": float(torch.exp(torch.cat([nll_q[x] for x in ks]).mean()))}
    return res


def main():
    from transformers import AutoConfig, AutoTokenizer
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    target = sys.argv[1]
    mx = target == "mxfp4"
    name = "mxfp4" if mx else os.path.basename(os.path.normpath(target))
    work = f"{ROOT}/work_eval_{name}"
    out = os.path.join(LOGS, f"eval_{name}")
    os.makedirs(work, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    config = AutoConfig.from_pretrained(MODEL)
    config._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(MODEL)
    ck = E.Checkpoint(MODEL)
    ctx = E.Ctx(config)
    Q = E.Quant(work)
    H, L, eps = config.hidden_size, config.num_hidden_layers, config.rms_norm_eps
    state = os.path.join(work, "state.pt")
    with torch.inference_mode():
        if os.path.exists(state):
            st = torch.load(state, map_location=E.DEV)
            ids, kinds, ref, qs, nxt, hist = st["ids"], st["kinds"], st["ref"], st["qs"], st["next"], st["hist"]
            del st
            E.log(f"resumed at layer {nxt}")
        else:
            ids, kinds = build_rows(tok, N_CHAT, N_TOOLS)
            emb = ck.load(["tok_embeddings.weight"])["tok_embeddings.weight"]
            ref = emb[ids.to(E.DEV)].float()
            del emb
            torch.cuda.empty_cache()
            qs, nxt, hist = ref.clone(), 0, []
            E.log(f"{name}: held-out rows {tuple(ids.shape)}, kinds {dict((k, kinds.count(k)) for k in ALL_KINDS)}")
        R, Tn = ids.shape
        sub = shared_rows(kinds)
        sub_t = torch.tensor(sub, device=E.DEV)
        kidx = {k: torch.tensor([i for i in sub if kinds[i] == k], device=E.DEV) for k in ALL_KINDS if k in kinds}
        for idx in range(nxt, L):
            path = os.path.join(target, f"layer-{idx:03d}.safetensors")
            while not mx and not os.path.exists(path):
                time.sleep(30)
            SL.acquire()                                   # one side job at a time beside a build
            t0 = time.time()
            lt = config.layer_types[idx]
            T = ck.load(ck.keys(f"layers.{idx}."))
            layer, sparse = E.build_layer(config, idx, T)
            for b in range(0, R, BS):
                ref[b:b + BS] = E.ffn_half(layer, sparse, E.attn_half(layer, ctx, lt, ref[b:b + BS]))
            if not mx:
                E.install_pack(layer, sparse, idx, path, Q, H)
            elif sparse:
                with safe_open(os.path.join(MXFP4, f"model-{idx + 2:05d}-of-00065.safetensors"), framework="pt", device="cpu") as f:
                    install_mxfp4(layer.mlp.experts.up_proj, f, f"layers.{idx}.feed_forward.up_proj")
                    install_mxfp4(layer.mlp.experts.down_proj, f, f"layers.{idx}.feed_forward.down_proj")
            for b in range(0, R, BS):
                qs[b:b + BS] = E.ffn_half(layer, sparse, E.attn_half(layer, ctx, lt, qs[b:b + BS]))
            errs = {k: round(E.tok_err(qs[i], ref[i])[0], 5) for k, i in kidx.items()}
            med, mean, p99 = E.tok_err(qs[sub_t], ref[sub_t])
            errs.update({"all": round(med, 5), "all_mean": round(mean, 5), "all_p99": round(p99, 5)})
            hist.append({"layer": idx, **errs})
            E.log(f"layer {idx:2d} held-out per-token stream error (median): " + "  ".join(f"{k} {v:.4f}" for k, v in errs.items())
                  + f"  | {time.time() - t0:.0f}s")
            del layer, T
            torch.cuda.empty_cache()
            if (idx + 1) % 4 == 0 or idx == L - 1:
                torch.save({"ids": ids, "kinds": kinds, "ref": ref, "qs": qs, "next": idx + 1, "hist": hist}, state + ".tmp")
                os.replace(state + ".tmp", state)
            json.dump(hist, open(out + "_stream.json", "w"), indent=1)
            SL.release()
        top_path = os.path.join(target, "top.safetensors")
        while not mx and not os.path.exists(top_path):
            time.sleep(30)
        SL.acquire()
        top = ck.load(["norm.weight", "output.weight"])
        nw, Wf = top["norm.weight"].float(), top["output.weight"].float()
        if mx:
            Wq = Wf.T                                      # the 4-bit release keeps the head in BF16
        else:
            with safe_open(top_path, framework="pt", device=str(E.DEV)) as f:
                ot = {s: f.get_tensor(f"output.{s}") for s in PARTS}
            Wq = Q.recon(ot, H, Wf.shape[0]).float()       # (in, out)
        ids = ids.to(E.DEV)
        nll_r, nll_q, kl, ag = (torch.zeros(R, Tn - 1, device=E.DEV) for _ in range(4))
        for r in range(R):
            tgt = ids[r, 1:]
            for i in range(0, Tn - 1, 512):
                j = min(i + 512, Tn - 1)
                t = tgt[i:j, None]
                lr = F.log_softmax(F.rms_norm(ref[r, i:j].float(), (H,), nw, eps).to(E.BF16).float() @ Wf.T, -1)
                lq = F.log_softmax(F.rms_norm(qs[r, i:j].float(), (H,), nw, eps).to(E.BF16).float() @ Wq, -1)
                nll_r[r, i:j] = -lr.gather(1, t).squeeze(1)
                nll_q[r, i:j] = -lq.gather(1, t).squeeze(1)
                kl[r, i:j] = (lr.exp() * (lr - lq)).sum(-1)
                ag[r, i:j] = (lr.argmax(-1) == lq.argmax(-1)).float()
        # which tokens count: all of a plain row, and on a chat-format row the ones the assistant writes
        seg = [segments(tok, ids[r].tolist())[1:] if kinds[r] in ("chat", "tools") else [kinds[r]] * (Tn - 1) for r in range(R)]
        keep = lambda r, s: (s in ASSISTANT) if kinds[r] in ("chat", "tools") else True
        mask = {k: torch.tensor([[kinds[r] == k and keep(r, s) for s in seg[r]] for r in range(R)], device=E.DEV)
                for k in ALL_KINDS}
        mask["all"] = torch.stack(list(mask.values())).any(0)
        res = {}
        for k, m in mask.items():
            vals = kl[m]
            srt = vals.sort().values
            n = vals.numel()
            res[k] = {"tokens": n, "kl": vals.mean().item(), "kl_median": vals.median().item(),
                      "kl_trim99": srt[:int(0.99 * n)].mean().item(), "top1_agreement": ag[m].mean().item(),
                      "ppl_bf16": nll_r[m].mean().exp().item(), "ppl": nll_q[m].mean().exp().item()}
            E.log(f"{k:>10}: {n} tokens  KL mean {res[k]['kl']:.5f} median {res[k]['kl_median']:.2e} without top 1 % "
                  f"{res[k]['kl_trim99']:.5f}  top-1 agreement {100 * res[k]['top1_agreement']:.2f} %  "
                  f"perplexity BF16 {res[k]['ppl_bf16']:.4f} {name} {res[k]['ppl']:.4f}")
        rows = {"count": R, "tokens": Tn, "sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
                "kinds": {k: kinds.count(k) for k in ALL_KINDS}}
        torch.save({"name": name, "ids": ids.cpu(), "kinds": kinds, "mask": {k: m.cpu() for k, m in mask.items()},
                    "nll_ref": nll_r.cpu(), "nll": nll_q.cpu(), "kl": kl.cpu(), "agree": ag.cpu()}, out + ".pt")
        json.dump({"name": name, "rows": rows, "stream": hist, "final": res}, open(out + ".json", "w"), indent=1)
        SL.release()
    E.log(f"{name}: done, {out}.json")


if __name__ == "__main__":
    main()
