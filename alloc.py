#!/usr/bin/env python
"""Bit allocation from the measurements.

Inputs
  survey.json  per MoE layer, on 8 sampled experts and held-out tokens: the error power each candidate width
               leaves in the layer's branch, for up_proj at 2/3/4 bits and down_proj at 3/4/5 bits, and for
               Amazon's MXFP4 experts (branch_share; the two matrices' errors add in power)
  sens2.json   per layer, measured over all experts: the per-token noise Amazon's MXFP4 experts add to the
               residual stream (mean over tokens of |delta|^2 / |h|^2)
  weights      optional per-layer weights (what a unit of per-token noise at that depth costs at the output,
               from the end-to-end depth-profile test); 1 everywhere if absent

Per-token noise of a candidate = (its branch share / MXFP4's branch share on the same experts and tokens) x the
measured MXFP4 noise of that layer. The allocation minimizes the weighted sum of noise over layers under the size
budget, by repeatedly giving one more bit to the (layer, matrix) where it removes the most. Each further bit
removes less than the one before (the error falls by a near-constant factor per bit), so this order is optimal
for the stated objective.

Usage: alloc.py <survey.json> <sens2.json> <out recipe.json> [pack bpw] [weights.json] [pinned "L:up,down;..."]
                [widths "upLo-upHi,downLo-downHi"] [cap on a layer's noise relative to MXFP4's]"""
import json
import sys

E_W = 63 * 256 * 2 * 8192 * 4096
DENSE_W = 64 * (10240 * 8192 + 8192 * 8192) + 63 * 2 * 8192 * 8192 + 2 * 8192 * 32768 + 262144 * 8192
UP_RANGE = (2, 4)        # the measured widths; a wider range (argument 7, "lo-hi,lo-hi") extrapolates
DOWN_RANGE = (3, 5)


def curve(cand, comp, lo, hi, scale):
    """per-token noise by bit width; widths outside the measured ones follow the layer's own measured decay"""
    meas = {int(k[len(comp):]): v["branch_share"] * scale for k, v in cand.items() if k.startswith(comp) and k[len(comp):].isdigit()}
    ks = sorted(meas)
    f_hi = min(max(meas[ks[-1]] / meas[ks[-2]], 0.15), 0.5)
    f_lo = min(max(meas[ks[1]] / meas[ks[0]], 0.15), 0.5)
    out = {}
    for k in range(lo, hi + 1):
        if k in meas:
            out[k] = meas[k]
        elif k > ks[-1]:
            out[k] = meas[ks[-1]] * f_hi ** (k - ks[-1])
        else:
            out[k] = meas[ks[0]] / f_lo ** (ks[0] - k)
    return out, set(ks)


def main():
    survey = json.load(open(sys.argv[1]))
    sens = json.load(open(sys.argv[2]))
    dst = sys.argv[3]
    bpw = float(sys.argv[4]) if len(sys.argv) > 4 else 3.25
    weights = json.load(open(sys.argv[5])) if len(sys.argv) > 5 and sys.argv[5] else {}
    pinned = {}
    if len(sys.argv) > 6 and sys.argv[6]:
        for part in sys.argv[6].split(";"):
            l, ud = part.split(":")
            pinned[int(l)] = tuple(int(x) for x in ud.split(","))
    global UP_RANGE, DOWN_RANGE
    if len(sys.argv) > 7 and sys.argv[7]:
        a, b = sys.argv[7].split(",")
        UP_RANGE, DOWN_RANGE = tuple(int(x) for x in a.split("-")), tuple(int(x) for x in b.split("-"))
    layers = sorted(int(k) for k in survey)
    assert layers == list(range(1, 64)), f"survey covers {len(layers)} layers"
    e_bits = (bpw * (E_W + DENSE_W) - DENSE_W * 6) / E_W
    budget = round(e_bits * 2 * len(layers))            # sum over layers of (up bits + down bits)
    w = {l: float(weights.get(str(l), 1.0)) for l in layers}
    cu, cd, measured, mx = {}, {}, {}, {}
    for l in layers:
        c = survey[str(l)]["cand"]
        mx[l] = sens["layers"][str(l)]["a1"]["mean"]                       # measured per-token noise of MXFP4 at this layer
        scale = mx[l] / c["mxfp4"]["branch_share"]
        # curves over a wide range for the tables and the comparison rows; the search stays inside the allowed widths
        cu[l], mu = curve(c, "up", 1, 6, scale)
        cd[l], md = curve(c, "down", 1, 7, scale)
        measured[l] = (mu, md)
    up = {l: UP_RANGE[0] for l in layers}
    dn = {l: DOWN_RANGE[0] for l in layers}
    # Optional cap: no layer's expert noise above `cap` times what Amazon's MXFP4 experts add at that layer.
    # Each layer starts at the cheapest combination that meets it; the remaining budget is then spent as before
    cap = float(sys.argv[8]) if len(sys.argv) > 8 and sys.argv[8] else None
    if cap is not None:
        for l in layers:
            ok = [(u + d, cu[l][u] + cd[l][d], u, d) for u in range(UP_RANGE[0], UP_RANGE[1] + 1)
                  for d in range(DOWN_RANGE[0], DOWN_RANGE[1] + 1) if cu[l][u] + cd[l][d] <= cap * mx[l]]
            if ok:
                _, _, up[l], dn[l] = min(ok)
            else:
                up[l], dn[l] = UP_RANGE[1], DOWN_RANGE[1]
    for l, (u, d) in pinned.items():
        up[l], dn[l] = u, d
    used = sum(up.values()) + sum(dn.values())
    assert used <= budget, "the minimum widths already exceed the budget"
    while used < budget:
        best = None
        for l in layers:
            if l in pinned:
                continue
            if up[l] < UP_RANGE[1]:
                g = w[l] * (cu[l][up[l]] - cu[l][up[l] + 1])
                if best is None or g > best[0]:
                    best = (g, l, "up")
            if dn[l] < DOWN_RANGE[1]:
                g = w[l] * (cd[l][dn[l]] - cd[l][dn[l] + 1])
                if best is None or g > best[0]:
                    best = (g, l, "down")
        if best[2] == "up":
            up[best[1]] += 1
        else:
            dn[best[1]] += 1
        used += 1

    def noise(u, d, weighted=True):
        return sum((w[l] if weighted else 1.0) * (cu[l][u[l]] + cd[l][d[l]]) for l in layers)

    def const(a, b):
        return {l: a for l in layers}, {l: b for l in layers}

    top = set(range(1, 8)) | {10} | set(range(12, 26)) | {27, 62, 63}
    alts = {
        "this allocation": (up, dn),
        "up 3 / down 3 everywhere (3.0 bits)": const(3, 3),
        "up 3 / down 4 in the first recipe's 25 layers, 3 elsewhere (same size)": ({l: 3 for l in layers}, {l: 4 if l in top else 3 for l in layers}),
        "up 2 / down 5 in those 25 layers, 4 elsewhere (same size, the first recipe)": ({l: 2 for l in layers}, {l: 5 if l in top else 4 for l in layers}),
        "up 4 / down 4 everywhere (4.0 bits)": const(4, 4),
    }
    e_final = used / (2 * len(layers))
    pack = (E_W * e_final + DENSE_W * 6) / (E_W + DENSE_W)
    print(f"budget {budget} = experts {e_final:.4f} bits, pack {pack:.4f} bpw, experts {E_W * e_final / 8 / 4 / 2**30:.1f} GiB a rank at world 4")
    print("layer weight up down | per-token noise x1e-6: chosen   MXFP4 | up2 up3 up4 | down3 down4 down5 | chosen/MXFP4")
    for l in layers:
        ex = "" if (up[l] in measured[l][0] and dn[l] in measured[l][1]) else "  (a width beyond the measured ones)"
        ch = cu[l][up[l]] + cd[l][dn[l]]
        print(f"{l:5d} {w[l]:6.2f} {up[l]:2d} {dn[l]:4d} | {1e6 * ch:8.1f} {1e6 * mx[l]:8.1f} | "
              + " ".join(f"{1e6 * cu[l][k]:7.1f}" for k in (2, 3, 4)) + " | " + " ".join(f"{1e6 * cd[l][k]:7.1f}" for k in (3, 4, 5))
              + f" | {ch / mx[l]:.2f}{ex}")
    print("\nper-token noise the routed experts add to the stream, summed over layers (weighted by the layer weights, and unweighted):")
    res = {}
    for name, (u, d) in alts.items():
        res[name] = {"weighted": noise(u, d), "unweighted": noise(u, d, False)}
        print(f"  {name:<78} {1e3 * res[name]['weighted']:8.3f} e-3   {1e3 * res[name]['unweighted']:8.3f} e-3")
    res["Amazon MXFP4 (4.25 bits)"] = {"weighted": sum(w[l] * mx[l] for l in layers), "unweighted": sum(mx.values())}
    print(f"  {'Amazon MXFP4 (4.25 bits), measured':<78} {1e3 * res['Amazon MXFP4 (4.25 bits)']['weighted']:8.3f} e-3   "
          f"{1e3 * res['Amazon MXFP4 (4.25 bits)']['unweighted']:8.3f} e-3")
    hist = {}
    for l in layers:
        hist[(up[l], dn[l])] = hist.get((up[l], dn[l]), 0) + 1
    print("combinations (up, down) -> number of layers:", dict(sorted(hist.items())))
    worst = max((cu[l][up[l]] + cd[l][dn[l]]) / mx[l] for l in layers)
    print(f"largest layer noise relative to MXFP4's at that layer: {worst:.2f}; layers above 1.0: "
          f"{[l for l in layers if cu[l][up[l]] + cd[l][dn[l]] > mx[l]]}")
    recipe = {"dense_bits": 6, "head_bits": 6, "up_bits": [3] + [up[l] for l in layers], "down_bits": [3] + [dn[l] for l in layers],
              "note": f"per-layer allocation from the survey; experts {e_final:.4f} bits, pack {pack:.4f} bpw",
              "estimated_noise": res, "layer_weights": {str(l): w[l] for l in layers}}
    json.dump(recipe, open(dst, "w"), indent=1)
    print("recipe written:", dst)


if __name__ == "__main__":
    main()
