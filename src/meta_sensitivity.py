#!/usr/bin/env python
"""Multiple-testing and small-k sensitivity for study-level tables.

For every study-level table (study_meta.py or replicate_ceiling.py output):

  per-study tests   normal-approximation p-values from the bootstrap standard
                    errors, for AUROC = 0.5 and for difference from baseline = 0,
                    with Benjamini-Hochberg q-values computed within each
                    (table, analysis, quantity) family;
  pooled estimates  DerSimonian-Laird random effects as in study_meta.py and the
                    Hartung-Knapp-Sidik-Jonkman variant, whose interval uses the
                    weighted residual variance and a t distribution with k-1
                    degrees of freedom, and its modified form in which that
                    variance factor is not allowed below 1 (HKSJ can be
                    narrower than DerSimonian-Laird when heterogeneity is low).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study_meta import random_effects


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study", nargs="+", required=True, help="label=path")
    p.add_argument("--analyses", default="matched,syn_matched,gene_matched")
    p.add_argument("--out-tests", required=True)
    p.add_argument("--out-pooled", required=True)
    return p.parse_args(argv)


def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(pv))
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def hksj(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float)
    pooled, pse, tau2, i2 = random_effects(est, se)
    k = len(est)
    if k < 2:
        return pooled, np.nan, np.nan, np.nan, np.nan, tau2
    w = 1.0 / (se ** 2 + tau2)
    q = np.sum(w * (est - pooled) ** 2) / (k - 1)
    t = stats.t.ppf(0.975, k - 1)
    se_hk = np.sqrt(q / np.sum(w))
    se_mod = np.sqrt(max(q, 1.0) / np.sum(w))
    return pooled, pooled - t * se_hk, pooled + t * se_hk, pooled - t * se_mod, pooled + t * se_mod, tau2


def main(argv=None):
    args = parse_args(argv)
    keep = set(args.analyses.split(","))
    tests, pooled = [], []
    for item in args.study:
        label, path = item.split("=", 1)
        df = pd.read_csv(path, sep="\t", dtype={"study": str})
        col = "model" if "model" in df.columns else "predictor"
        df = df[df["analysis"].isin(keep)]
        for qty, ek, sk, null in (("auroc", "auroc", "se", 0.5), ("diff_vs_base", "diff", "diff_se", 0.0)):
            if ek not in df.columns:
                continue
            sub = df[np.isfinite(df[ek]) & np.isfinite(df[sk]) & (df[sk] > 0)].copy()
            for an, g in sub.groupby("analysis", sort=False):
                z = (g[ek].values - null) / g[sk].values
                p = 2 * stats.norm.sf(np.abs(z))
                q = bh(p)
                for (_, r), pv, qv in zip(g.iterrows(), p, q):
                    tests.append(dict(table=label, analysis=an, quantity=qty, study=r["study"],
                                      predictor=r[col], estimate=r[ek], se=r[sk], p=pv, q_bh=qv))
                for m, gm in g.groupby(col, sort=False):
                    est, se = gm[ek].values, gm[sk].values
                    dl, dl_se, tau2, i2 = random_effects(est, se)
                    hk, hk_lo, hk_hi, md_lo, md_hi, _ = hksj(est, se)
                    pooled.append(dict(table=label, analysis=an, quantity=qty, predictor=m,
                                       k=len(gm), dl=dl, dl_lo=dl - 1.96 * dl_se, dl_hi=dl + 1.96 * dl_se,
                                       hksj_lo=hk_lo, hksj_hi=hk_hi, mhksj_lo=md_lo,
                                       mhksj_hi=md_hi, tau2=tau2))
    t = pd.DataFrame(tests)
    t.to_csv(args.out_tests, sep="\t", index=False, float_format="%.6g")
    pdf = pd.DataFrame(pooled)
    pdf.to_csv(args.out_pooled, sep="\t", index=False, float_format="%.6f")
    for (label, an, qty), g in t.groupby(["table", "analysis", "quantity"], sort=False):
        null = 0.5 if qty == "auroc" else 0.0
        sig = g[g.q_bh < 0.05]
        print("%-12s %-13s %-13s tests %4d  p<0.05 %3d  BH q<0.05 %3d  %s" % (
            label, an, qty, len(g), int((g.p < 0.05).sum()), len(sig),
            "; ".join("%s %s %.3f" % (r.study, r.predictor, r.estimate) for r in sig.itertuples())[:200]),
            flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
