#!/usr/bin/env python
"""Bootstrap confidence intervals for every stratum from a saved score matrix.

Point estimates reproduce ``kaggle_run.py`` exactly: the same seed, the same
order of subsampling, the same trapezoidal AUPR as the published
``cal_metrics``.  Intervals come from a stratified bootstrap that resamples
positives and negatives separately, so class balance is held fixed.
"""

from __future__ import absolute_import, division, print_function

import argparse
import glob
import os
import sys
import time

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

PRIMARY = ["k562_30033366", "jurkat_30033366", "22rv1_36060092"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", required=True)
    p.add_argument("--eval-dir", default="out/eval")
    p.add_argument("--model", required=True)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", default=None)
    return p.parse_args(argv)


def subsample(rng, arr, n):
    arr = np.asarray(arr).reshape(-1, 2)
    if n >= len(arr):
        return arr
    return arr[np.sort(rng.choice(len(arr), size=n, replace=False))]


def aupr(y, s):
    precision, recall, _ = precision_recall_curve(y, s)
    return auc(recall, precision)


def lookup(score, pairs):
    pairs = np.asarray(pairs).reshape(-1, 2)
    return np.asarray(score[pairs[:, 0], pairs[:, 1]], dtype=np.float64)


def evaluate(score, pos, neg, n_boot, seed):
    sp_, sn = lookup(score, pos), lookup(score, neg)
    y = np.r_[np.ones(len(sp_)), np.zeros(len(sn))]
    s = np.r_[sp_, sn]
    point_auc, point_pr = roc_auc_score(y, s), aupr(y, s)
    rng = np.random.RandomState(seed)
    boots_auc, boots_pr = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        bp = sp_[rng.randint(0, len(sp_), len(sp_))]
        bn = sn[rng.randint(0, len(sn), len(sn))]
        bs = np.r_[bp, bn]
        boots_auc[b] = roc_auc_score(y, bs)
        boots_pr[b] = aupr(y, bs)
    lo_a, hi_a = np.percentile(boots_auc, [2.5, 97.5])
    lo_p, hi_p = np.percentile(boots_pr, [2.5, 97.5])
    return {
        "AUROC": point_auc, "AUROC_lo": lo_a, "AUROC_hi": hi_a,
        "AUPR": point_pr, "AUPR_lo": lo_p, "AUPR_hi": hi_p,
        "AUPR_chance": len(sp_) / float(len(sp_) + len(sn)),
        "p_auroc_le_half": float(np.mean(boots_auc <= 0.5)),
    }


def main(argv=None):
    args = parse_args(argv)
    score = np.load(args.scores, mmap_mode="r")
    train = np.load(os.path.join(args.eval_dir, "train.npz"))
    out = args.out or os.path.join(
        os.path.dirname(os.path.abspath(args.scores)),
        "ci_%s.tsv" % args.model.lower())

    jobs = [("synlethdb_valid", "holdout_1to1", train["valid_pos"],
             train["valid_neg"])]
    names = sorted(os.path.splitext(os.path.basename(f))[0]
                   for f in glob.glob(os.path.join(args.eval_dir, "*.npz"))
                   if not f.endswith("train.npz"))
    names = [n for n in PRIMARY if n in names] + [n for n in names
                                                  if n not in PRIMARY]
    for name in names:
        e = np.load(os.path.join(args.eval_dir, name + ".npz"))
        pos = np.asarray(e["eval_pos"]).reshape(-1, 2)
        neg = np.asarray(e["eval_neg"]).reshape(-1, 2)
        conf = np.asarray(e["eval_neg_conflict"]).reshape(-1, 2)
        leak = np.asarray(e["eval_pos_leaked"]).reshape(-1, 2)
        both = np.vstack([neg, conf]) if len(conf) else neg
        if len(pos) >= args.min_pos and len(neg):
            rng = np.random.RandomState(args.seed)
            jobs += [
                (name, "clean_1to1", pos, subsample(rng, neg, len(pos))),
                (name, "clean_all", pos, neg),
                (name, "conflict_1to1", pos, subsample(rng, both, len(pos))),
                (name, "conflict_all", pos, both),
            ]
            if len(conf) >= args.min_pos:
                jobs.append((name, "conflict_only", pos, conf))
        if len(leak) >= args.min_pos and len(neg):
            rng = np.random.RandomState(args.seed)
            jobs.append((name, "leaked_1to1", leak,
                         subsample(rng, neg, len(leak))))

    cols = ["model", "stratum", "variant", "n_pos", "n_neg", "AUROC",
            "AUROC_lo", "AUROC_hi", "AUPR", "AUPR_lo", "AUPR_hi",
            "AUPR_chance", "p_auroc_le_half"]
    t0 = time.time()
    with open(out, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for stratum, variant, pos, neg in jobs:
            r = evaluate(score, pos, neg, args.boot, args.seed)
            row = [args.model, stratum, variant, str(len(pos)), str(len(neg))]
            row += ["%.6f" % r[c] for c in cols[5:]]
            fh.write("\t".join(row) + "\n")
            print("%-18s %-14s %5d/%-6d AUROC %.3f [%.3f, %.3f]  AUPR %.3f "
                  "(chance %.3f)" % (stratum, variant, len(pos), len(neg),
                                     r["AUROC"], r["AUROC_lo"], r["AUROC_hi"],
                                     r["AUPR"], r["AUPR_chance"]))
    print()
    print("%d rows, %d bootstrap draws each, %.1f s" % (len(jobs), args.boot,
                                                       time.time() - t0))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
