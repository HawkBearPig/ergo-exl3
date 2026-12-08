#!/usr/bin/env python
"""Times one batch of 16 expert-sized matrices through the quantizer, as the main run calls it, with the
encoder's kernel choice forced by EXL3_QT_OPTIMIZED (0 generic, 1 the dense specializations). The B300 gets
the generic kernel by default. Prints the time and a hash of the encoded tensors, so the two choices can be
compared for speed and for identical output.  Usage: qt_bench.py <bits> [in] [out]"""
import hashlib, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergoq as E
K = int(sys.argv[1]); n_in = int(sys.argv[2]) if len(sys.argv) > 2 else 8192; n_out = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
with torch.inference_mode():
    Q = E.Quant("/workspace/work_pilot")
    g = torch.Generator(device="cpu").manual_seed(5)
    W = [(torch.randn(n_in, n_out, generator=g) * 0.02).to(E.DEV, torch.bfloat16) for _ in range(16)]
    X = torch.randn(32768, n_in, generator=g).to(E.DEV)
    X = X + 0.5 * X.roll(1, dims=1)
    H = X.T @ X
    Hs = [H.clone() for _ in range(16)]
    del X, H
    torch.cuda.synchronize(); t0 = time.time()
    ots, perrs = Q.batch(W, Hs, [32768] * 16, K, [f"bench.{i}" for i in range(16)], 0)
    torch.cuda.synchronize(); dt = time.time() - t0
    h = hashlib.sha256()
    for ot in ots:
        for k in ("trellis", "suh", "svh"):
            h.update(ot[k].detach().cpu().numpy().tobytes())
    print(f"K={K} {n_in}x{n_out} EXL3_QT_OPTIMIZED={os.environ.get('EXL3_QT_OPTIMIZED', 'unset')}: {dt:.1f}s  output {h.hexdigest()[:16]}  proxy {sum(p for p in perrs if p is not None) / 16:.5f}", flush=True)
