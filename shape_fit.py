#!/usr/bin/env python
"""Layer weights from the depth-profile test.

Model: the end-to-end divergence D is a monotone function g of a weighted sum of the per-layer noise,
D = g(sum_L w_L n_L). The uniform profiles (every layer's error scaled by alpha, noise by s = alpha^2) trace g.
A profile that halves the error in a set A of layers has D = g(W - 0.75 W_A), so its D, read back through g,
gives W_A / W: the share of the weighted sum that A's layers carry. Halves against quarters test the model
(the quarters' shares must add up to the halves'). A layer's weight is then its group's share divided by the
group's measured noise.

Usage: shape_fit.py [metric] -> prints the table and writes /workspace/logs/weights_<metric>.json"""
import json
import math
import sys

shape = json.load(open("/workspace/logs/shape.json"))
sens = json.load(open("/workspace/logs/sens2.json"))
F = shape["final"]


def metric(name, m):
    f = F[name]
    if m == "hidden":
        return f["hidden_err_median"] ** 2
    grp, key = m.split(".")
    return f[grp][key]


def analyse(m, verbose=True):
    uni = sorted(((float(n.split()[1]) ** 2, metric(n, m)) for n in F if n.startswith("uniform")))   # (s, D), s ascending
    floor = metric("tiny (1/32) in every layer", m)
    floor1 = metric("tiny (1/32) in layer 1 only", m)

    def g_inv(d):
        """noise scale s whose uniform profile gives divergence d (log-log interpolation, extrapolated at the ends)"""
        pts = [(math.log(s), math.log(v)) for s, v in uni]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if y0 <= math.log(d) <= y1 or (x0, y0) == pts[0] and math.log(d) < y0 or (x1, y1) == pts[-1] and math.log(d) > y1:
                return math.exp(x0 + (math.log(d) - y0) * (x1 - x0) / (y1 - y0))
        return float("nan")

    groups = {"1-31": (1, 31), "32-63": (32, 63), "1-15": (1, 15), "16-31": (16, 31), "32-47": (32, 47), "48-63": (48, 63)}
    share = {}
    for gname in groups:
        d = metric(f"half error in layers {gname}", m)
        share[gname] = (1.0 - g_inv(d)) / 0.75
    if verbose:
        print(f"== metric {m}")
        print("  uniform profiles (noise scale s = alpha^2 -> D): " + "  ".join(f"{s:.3f}: {v:.3e}" for s, v in uni))
        exps = [math.log(uni[i + 1][1] / uni[i][1]) / math.log(uni[i + 1][0] / uni[i][0]) for i in range(len(uni) - 1)]
        print("  local exponent d log D / d log s between neighbours: " + " ".join(f"{e:.2f}" for e in exps) + "  (1 = proportional to noise)")
        print(f"  floor: tiny error in every layer {floor:.3e}, in layer 1 only {floor1:.3e}; MXFP4 {uni[-1][1]:.3e}")
        print("  share of the weighted noise carried by a group of layers: " + "  ".join(f"{k}: {v:.2f}" for k, v in share.items()))
        print(f"  consistency: halves sum {share['1-31'] + share['32-63']:.2f} (model: 1.00); quarters 1-15 + 16-31 = "
              f"{share['1-15'] + share['16-31']:.2f} against the half {share['1-31']:.2f}; 32-47 + 48-63 = "
              f"{share['32-47'] + share['48-63']:.2f} against {share['32-63']:.2f}")
    return share, groups


def main():
    metrics = [sys.argv[1]] if len(sys.argv) > 1 else ["all.kl_trim99", "natural.kl_trim99", "all.disagree", "all.kl", "hidden"]
    n_mx = {int(k): v["a1"]["mean"] for k, v in sens["layers"].items()}
    for m in metrics:
        share, groups = analyse(m)
        q = {k: max(share[k], 1e-3) for k in ("1-15", "16-31", "32-47", "48-63")}
        tot = sum(q.values())
        w = {}
        for k, (lo, hi) in groups.items():
            if k in q:
                gn = sum(n_mx[l] for l in range(lo, hi + 1))
                for l in range(lo, hi + 1):
                    w[str(l)] = (q[k] / tot) / gn
        mean_w = sum(w.values()) / len(w)
        w = {k: v / mean_w for k, v in w.items()}
        print("  layer weight by quarter (mean 1): " + "  ".join(f"{k}: {w[str(groups[k][0])]:.2f}" for k in q))
        json.dump(w, open(f"/workspace/logs/weights_{m.replace('.', '_')}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
