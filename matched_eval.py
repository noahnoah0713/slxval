#!/usr/bin/env python
"""Popularity-matched evaluation.

Negatives are reweighted so that their distribution of pair popularity (the
summed training degree of the two genes) matches the positives within
quantile bins.  The popularity baseline should then sit near 0.5; any model
above it is ranking on something other than gene popularity.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PRIMARY = ["k562_30033366", "jurkat_30033366", "22rv1_36060092"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def weights(dpos, dneg, n_bins):
    edges = np.unique(np.quantile(dpos, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        edges = np.array([dpos.min(), dpos.max() + 1e-9])
    edges[-1] = np.nextafter(edges[-1], np.inf)
    bp = np.clip(np.searchsorted(edges, dpos, side="right") - 1, 0, len(edges) - 2)
    inside = (dneg >= edges[0]) & (dneg < edges[-1])
    bn = np.clip(np.searchsorted(edges, dneg, side="right") - 1, 0, len(edges) - 2)
    k = len(edges) - 1
    cp = np.bincount(bp, minlength=k).astype(float)
    cn = np.bincount(bn[inside], minlength=k).astype(float)
    keep_pos = cn[bp] > 0
    wn = np.zeros(len(dneg))
    ok = inside & (cp[bn] > 0)
    wn[ok] = (cp[bn[ok]] / cp[cn > 0].sum()) / cn[bn[ok]]
    wn *= keep_pos.sum() / wn.sum() if wn.sum() > 0 else 0
    return keep_pos, wn


def wauc(sp, sn, wn):
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    w = np.r_[np.ones(len(sp)), wn]
    return roc_auc_score(y, np.r_[sp, sn], sample_weight=w)


def main(argv=None):
    args = parse_args(argv)
    train = np.load(os.path.join(args.eval_dir, "train.npz"))
    tp = np.asarray(train["train_pos"]).reshape(-1, 2)
    deg = np.bincount(tp.ravel(), minlength=int(train["num_node"][0]))
    mats = {}
    for item in args.scores:
        name, path = item.split("=", 1)
        mats[name] = np.load(path, mmap_mode="r")

    jobs = [("synlethdb_valid", np.asarray(train["valid_pos"]).reshape(-1, 2),
             np.asarray(train["valid_neg"]).reshape(-1, 2))]
    names = sorted(os.path.splitext(os.path.basename(f))[0]
                   for f in glob.glob(os.path.join(args.eval_dir, "*.npz"))
                   if not f.endswith("train.npz"))
    names = [n for n in PRIMARY if n in names] + [n for n in names
                                                  if n not in PRIMARY]
    for n in names:
        e = np.load(os.path.join(args.eval_dir, n + ".npz"))
        pos = np.asarray(e["eval_pos"]).reshape(-1, 2)
        neg = np.asarray(e["eval_neg"]).reshape(-1, 2)
        if len(pos) >= args.min_pos and len(neg):
            jobs.append((n, pos, neg))

    cols = ["stratum", "n_pos", "n_pos_matched", "n_neg", "eff_n_neg"]
    for m in mats:
        cols += [m, m + "_lo", m + "_hi"]
    rows = []
    for name, pos, neg in jobs:
        dp = deg[pos[:, 0]] + deg[pos[:, 1]]
        dn = deg[neg[:, 0]] + deg[neg[:, 1]]
        keep, wn = weights(dp.astype(float), dn.astype(float), args.bins)
        pos_m, dpos_m = pos[keep], dp[keep]
        use = wn > 0
        neg_m, wn_m = neg[use], wn[use]
        if len(pos_m) < args.min_pos or len(neg_m) < 2:
            continue
        eff = wn_m.sum() ** 2 / (wn_m ** 2).sum()
        row = {"stratum": name, "n_pos": len(pos), "n_pos_matched": len(pos_m),
               "n_neg": len(neg_m), "eff_n_neg": round(float(eff), 1)}
        rng = np.random.RandomState(args.seed)
        idx_p = [rng.randint(0, len(pos_m), len(pos_m)) for _ in range(args.boot)]
        idx_n = [rng.randint(0, len(neg_m), len(neg_m)) for _ in range(args.boot)]
        for m, mat in mats.items():
            sp = np.asarray(mat[pos_m[:, 0], pos_m[:, 1]], dtype=np.float64)
            sn = np.asarray(mat[neg_m[:, 0], neg_m[:, 1]], dtype=np.float64)
            point = wauc(sp, sn, wn_m)
            boots = np.array([wauc(sp[a], sn[b], wn_m[b])
                              for a, b in zip(idx_p, idx_n)])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            row[m], row[m + "_lo"], row[m + "_hi"] = point, lo, hi
        rows.append(row)
        print("%-20s pos %5d->%-5d neg %6d (eff %7.1f)  " % (
            name, len(pos), len(pos_m), len(neg_m), eff) + "  ".join(
            "%s %.3f [%.3f,%.3f]" % (m, row[m], row[m + "_lo"], row[m + "_hi"])
            for m in mats), flush=True)

    with open(args.out, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(("%.6f" % r[c]) if isinstance(r[c], float)
                               else str(r[c]) for c in cols) + "\n")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
