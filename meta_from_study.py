#!/usr/bin/env python
"""Random-effects meta-analysis recomputed from study-level tables.

Reads one or more study-level tables written by study_meta.py or
replicate_ceiling.py (columns analysis, study, model or predictor, auroc, se and
optionally diff, diff_se), drops the studies given in --exclude and rows
without a usable standard error, and pools every (analysis, predictor) with the
DerSimonian-Laird estimator, for the AUROC and for the difference from the
baseline where present.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from study_meta import random_effects


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study", nargs="+", required=True)
    p.add_argument("--exclude", default="")
    p.add_argument("--analyses", default="")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def pool(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float)
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    if not ok.any():
        return None
    pooled, pse, tau2, i2 = random_effects(est[ok], se[ok])
    return int(ok.sum()), pooled, pooled - 1.96 * pse, pooled + 1.96 * pse, tau2, i2


def main(argv=None):
    args = parse_args(argv)
    df = pd.concat([pd.read_csv(f, sep="\t", dtype={"study": str}) for f in args.study],
                   ignore_index=True)
    col = "model" if "model" in df.columns else "predictor"
    excluded = set(x for x in args.exclude.split(",") if x)
    df = df[~df["study"].isin(excluded)]
    if args.analyses:
        df = df[df["analysis"].isin(args.analyses.split(","))]
    rows = []
    for (an, m), g in df.groupby(["analysis", col], sort=False):
        for qty, ek, sk in (("auroc", "auroc", "se"), ("diff_vs_base", "diff", "diff_se")):
            if ek not in g.columns:
                continue
            r = pool(g[ek].values, g[sk].values)
            if r is None:
                continue
            rows.append(dict(analysis=an, predictor=m, quantity=qty, k_studies=r[0],
                             pooled=r[1], lo=r[2], hi=r[3], tau2=r[4], i2=r[5]))
    out = pd.DataFrame(rows)
    out.to_csv(args.out, sep="\t", index=False, float_format="%.6f")
    for _, r in out.iterrows():
        print("%-14s %-14s %-12s k=%d %.3f [%.3f, %.3f]" % (
            r.analysis, r.predictor, r.quantity, r.k_studies, r.pooled, r.lo, r.hi), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
