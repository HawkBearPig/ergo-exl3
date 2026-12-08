#!/usr/bin/env python
"""Puts evalpack.py's results side by side, as the two Markdown tables of the model card.

Usage: evaltable.py <name> [<name> ...]

A name is what evalpack.py gave its result: mxfp4, or a pack directory's name. It reads
/workspace/logs/eval_<name>.json. A path to a result file works in place of a name.

The runs must have scored the same rows against the same BF16 states. Each result carries a hash of its rows
and BF16's perplexity by kind of text, and this script stops if either differs between the runs."""
import json
import os
import sys

LOGS = "/workspace/logs"
KINDS = (("chat", "Chat sessions, assistant tokens"), ("tools", "Tool-call sessions, assistant tokens"),
         ("code", "Source code"), ("technical", "Technical writing"), ("prose", "Literary prose"),
         ("all", "All of the above"))
DEPTHS = (7, 15, 23, 31, 39, 47, 55, 63)


def load(name):
    path = name if name.endswith(".json") else os.path.join(LOGS, f"eval_{name}.json")
    r = json.load(open(path))
    assert "final" in r, f"{path}: the run has not finished"
    return r


def check(runs):
    """Every run against the first: the same rows and the same BF16 figures"""
    a = runs[0]
    for b in runs[1:]:
        assert b["rows"]["sha256"] == a["rows"]["sha256"], f"{b['name']} scored other rows than {a['name']}"
        for k, _ in KINDS:
            x, y = a["final"][k], b["final"][k]
            assert x["tokens"] == y["tokens"], f"{k}: {b['name']} counts {y['tokens']} tokens, {a['name']} {x['tokens']}"
            assert abs(x["ppl_bf16"] - y["ppl_bf16"]) <= 1e-6 * x["ppl_bf16"], \
                f"{k}: BF16 perplexity {y['ppl_bf16']} in {b['name']} and {x['ppl_bf16']} in {a['name']}"


def tables(runs):
    names = [r["name"] for r in runs]
    out = ["| Text | Tokens | Perplexity, BF16 | " + " | ".join(f"KL, {n} | Agreement, {n} | Perplexity, {n}" for n in names) + " |",
           "|---|---:|---:|" + "---:|---:|---:|" * len(names)]
    for k, label in KINDS:
        f0 = runs[0]["final"][k]
        cells = [label, f"{f0['tokens']:,}", f"{f0['ppl_bf16']:.3f}"]
        for r in runs:
            f = r["final"][k]
            cells += [f"{f['kl']:.4f}", f"{100 * f['top1_agreement']:.2f} %", f"{f['ppl']:.3f}"]
        out.append("| " + " | ".join(cells) + " |")
    out += ["", "| After layer | " + " | ".join(str(d) for d in DEPTHS) + " |", "|---|" + "---:|" * len(DEPTHS)]
    for r in runs:
        by = {h["layer"]: h for h in r["stream"]}
        out.append(f"| {r['name']} | " + " | ".join(f"{100 * by[d]['all']:.1f} %" for d in DEPTHS) + " |")
    return "\n".join(out)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    runs = [load(n) for n in sys.argv[1:]]
    check(runs)
    print(tables(runs))


if __name__ == "__main__":
    main()
