#!/usr/bin/env python
"""Equivalence bounds from random-effects meta-analysis tables.

For every pooled estimate the standard error is recovered from its 95% CI and
the one-sided 95% bounds (the TOST bounds at alpha 0.05) and the minimal
difference detectable with 80% power at two-sided alpha 0.05 are reported.
"""

import argparse
import os
import sys

import pandas as pd


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meta", nargs="+", required=True, help="label=path")
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    frames = []
    for item in args.meta:
        label, path = item.split("=", 1)
        d = pd.read_csv(path, sep="\t")
        name = "model" if "model" in d.columns else "predictor"
        d = d.rename(columns={name: "model"})
        d.insert(0, "source", label)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["se"] = (d["hi"] - d["lo"]) / 3.92
    d["lower_one_sided_95"] = d["pooled"] - 1.645 * d["se"]
    d["upper_one_sided_95"] = d["pooled"] + 1.645 * d["se"]
    d["mde_80"] = 2.8 * d["se"]
    diff = d["quantity"] == "diff_vs_base"
    d["equivalent_within_margin"] = ""
    d.loc[diff, "equivalent_within_margin"] = (
        (d.loc[diff, "lower_one_sided_95"] > -args.margin)
        & (d.loc[diff, "upper_one_sided_95"] < args.margin)).map({True: "yes", False: "no"})
    cols = ["source", "analysis", "model", "quantity", "k_studies", "pooled", "lo", "hi", "se",
            "lower_one_sided_95", "upper_one_sided_95", "mde_80", "equivalent_within_margin"]
    d[cols].to_csv(args.out, sep="\t", index=False, float_format="%.4f")
    m = d[diff & (d["analysis"] == "matched")]
    for src, g in m.groupby("source"):
        print("%-12s matched diff vs baseline: max upper bound %.3f, equivalent within +-%.2f: %d/%d"
              % (src, g["upper_one_sided_95"].max(), args.margin,
                 (g["equivalent_within_margin"] == "yes").sum(), len(g)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
