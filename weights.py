"""Combine the quarter weights of three robust end-to-end measures (KL without the top 1 % of tokens on all rows
and on natural text, and the final hidden state's per-token error) into one weight per layer, and print the
depth-profile test's figures by kind of text."""
import json

shape = json.load(open("/workspace/logs/shape.json"))
print("profile | by kind: KL mean / without top 1 % / top-1 disagreement")
for n, f in shape["final"].items():
    print(f"  {n:<30} " + " | ".join(f"{k}: {f[k]['kl']:.4f} / {f[k]['kl_trim99']:.4f} / {100 * f[k]['disagree']:.2f} %" for k in ("natural", "chat", "tools")))
ws = [json.load(open(f"/workspace/logs/weights_{m}.json")) for m in ("all_kl_trim99", "natural_kl_trim99", "hidden")]
w = {k: sum(x[k] for x in ws) / len(ws) for k in ws[0]}
mean = sum(w.values()) / len(w)
w = {k: v / mean for k, v in w.items()}
json.dump(w, open("/workspace/logs/weights.json", "w"), indent=1)
# The test resolves quarters of the depth. A weight that jumps at the quarter boundaries would put a jump in the
# allocation there; interpolate between the quarters' centres instead (flat beyond the outer centres)
cx = [8.0, 23.5, 39.5, 55.5]
cy = [w["1"], w["16"], w["32"], w["48"]]
def interp(l):
    if l <= cx[0]:
        return cy[0]
    if l >= cx[-1]:
        return cy[-1]
    for i in range(3):
        if cx[i] <= l <= cx[i + 1]:
            return cy[i] + (cy[i + 1] - cy[i]) * (l - cx[i]) / (cx[i + 1] - cx[i])
ws = {str(l): interp(l) for l in range(1, 64)}
m = sum(ws.values()) / len(ws)
ws = {k: v / m for k, v in ws.items()}
json.dump(ws, open("/workspace/logs/weights_smooth.json", "w"), indent=1)
print("smoothed weights at layers 1, 8, 16, 24, 32, 40, 48, 56, 63: " + " ".join(f"{ws[str(l)]:.2f}" for l in (1, 8, 16, 24, 32, 40, 48, 56, 63)))
print("combined layer weights (mean 1): layers 1-15 %.2f, 16-31 %.2f, 32-47 %.2f, 48-63 %.2f" % (w["1"], w["16"], w["32"], w["48"]))
