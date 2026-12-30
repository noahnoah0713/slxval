#!/usr/bin/env python
"""Compare our SynLethDB validation metrics with the benchmark's published table.

The published values are the authors' summary_all_matrics.csv rows for random
negative sampling, CV1 and a 1:1 positive to negative ratio.
"""

import argparse
import os
import sys

import pandas as pd


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--published", required=True)
    p.add_argument("--results", nargs="+", required=True, help="MODEL=results.tsv")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    pub = pd.read_csv(args.published)
    pub = pub[pub["NSM"] == "random"].set_index("Model")
    rows = []
    for item in args.results:
        model, path = item.split("=", 1)
        r = pd.read_csv(path, sep="\t")
        v = r[r["stratum"] == "synlethdb_valid"].iloc[0]
        p = pub.loc[model.lower()]
        rec = {"model": model}
        for k in ("AUROC", "AUPR", "F1"):
            rec["ours_" + k] = float(v[k])
            rec["published_" + k] = float(p["CV1,1," + k])
            rec["diff_" + k] = rec["ours_" + k] - rec["published_" + k]
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(args.out, sep="\t", index=False, float_format="%.4f")
    print(out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
