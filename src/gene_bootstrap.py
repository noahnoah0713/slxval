#!/usr/bin/env python
"""Gene-level (node) bootstrap for pair-level AUROC.

Pairs that share a gene are not independent, so resampling pairs understates
uncertainty.  Here genes are resampled with replacement and every pair is
weighted by the product of its two genes' multiplicities.  The same draws are
used for every model, so the difference to the popularity baseline gets its
own interval.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matched_eval import weights as match_weights

PRIMARY = ["k562_30033366", "jurkat_30033366", "22rv1_36060092"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--baseline", default="DEG")
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", required=True)
    p.add_argument("--only", default=None)
    return p.parse_args(argv)


def subsample(rng, arr, n):
    if n >= len(arr):
        return arr
    return arr[np.sort(rng.choice(len(arr), size=n, replace=False))]


def wauc(y, s, w):
    keep = w > 0
    y, s, w = y[keep], s[keep], w[keep]
    if y.min() == y.max():
        return np.nan
    return roc_auc_score(y, s, sample_weight=w)


def main(argv=None):
    args = parse_args(argv)
    train = np.load(os.path.join(args.eval_dir, "train.npz"))
    tp = np.asarray(train["train_pos"]).reshape(-1, 2)
    deg = np.bincount(tp.ravel(), minlength=int(train["num_node"][0]))
    mats = {}
    for item in args.scores:
        name, path = item.split("=", 1)
        mats[name] = np.load(path, mmap_mode="r")
    models = [m for m in mats if m != args.baseline]

    names = sorted(os.path.splitext(os.path.basename(f))[0]
                   for f in glob.glob(os.path.join(args.eval_dir, "*.npz"))
                   if not f.endswith("train.npz"))
    names = [n for n in PRIMARY if n in names] + [n for n in names
                                                  if n not in PRIMARY]
    names = ["synlethdb_valid"] + names
    if args.only:
        names = [n for n in names if n in args.only.split(",")]
    out = open(args.out, "w")
    cols = ["stratum", "analysis", "model", "n_pos", "n_neg", "n_genes",
            "auroc", "lo", "hi", "diff_vs_base", "diff_lo", "diff_hi",
            "p_diff_le0"]
    out.write("\t".join(cols) + "\n")

    for name in names:
        if name == "synlethdb_valid":
            pos = np.asarray(train["valid_pos"]).reshape(-1, 2)
            neg = np.asarray(train["valid_neg"]).reshape(-1, 2)
        else:
            e = np.load(os.path.join(args.eval_dir, name + ".npz"))
            pos = np.asarray(e["eval_pos"]).reshape(-1, 2)
            neg = np.asarray(e["eval_neg"]).reshape(-1, 2)
        if len(pos) < args.min_pos or len(neg) == 0:
            continue
        rng = np.random.RandomState(args.seed)
        neg11 = subsample(rng, neg, len(pos))

        dp = (deg[pos[:, 0]] + deg[pos[:, 1]]).astype(float)
        dn = (deg[neg[:, 0]] + deg[neg[:, 1]]).astype(float)
        keep, wn = match_weights(dp, dn, args.bins)
        analyses = {
            "clean_1to1": (pos, neg11, np.ones(len(pos)), np.ones(len(neg11))),
            "matched": (pos[keep], neg[wn > 0], np.ones(int(keep.sum())),
                        wn[wn > 0]),
        }
        for label, (p, n, wp, wn_) in analyses.items():
            if len(p) < args.min_pos or len(n) < 2:
                continue
            pairs = np.vstack([p, n])
            y = np.r_[np.ones(len(p)), np.zeros(len(n))]
            base_w = np.r_[wp, wn_]
            genes, inv = np.unique(pairs.ravel(), return_inverse=True)
            inv = inv.reshape(-1, 2)
            scores = {m: np.asarray(mats[m][pairs[:, 0], pairs[:, 1]],
                                    dtype=np.float64) for m in mats}
            point = {m: wauc(y, scores[m], base_w) for m in mats}
            draws = {m: [] for m in mats}
            brng = np.random.RandomState(args.seed + 7)
            for _ in range(args.boot):
                mult = np.bincount(brng.randint(0, len(genes), len(genes)),
                                   minlength=len(genes)).astype(float)
                w = base_w * mult[inv[:, 0]] * mult[inv[:, 1]]
                for m in mats:
                    draws[m].append(wauc(y, scores[m], w))
            draws = {m: np.asarray(v) for m, v in draws.items()}
            ok = np.all([np.isfinite(draws[m]) for m in mats], axis=0)
            line = []
            for m in mats:
                lo, hi = np.percentile(draws[m][ok], [2.5, 97.5])
                if m == args.baseline:
                    d = (np.nan, np.nan, np.nan, np.nan)
                else:
                    diff = draws[m][ok] - draws[args.baseline][ok]
                    dlo, dhi = np.percentile(diff, [2.5, 97.5])
                    d = (point[m] - point[args.baseline], dlo, dhi,
                         float(np.mean(diff <= 0)))
                row = [name, label, m, str(len(p)), str(len(n)),
                       str(len(genes)), "%.6f" % point[m], "%.6f" % lo,
                       "%.6f" % hi] + ["%.6f" % x for x in d]
                out.write("\t".join(row) + "\n")
                line.append("%s %.3f[%.3f,%.3f]" % (m, point[m], lo, hi))
            out.flush()
            print("%-20s %-10s genes %4d  " % (name, label, len(genes))
                  + "  ".join(line), flush=True)
    out.close()
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
