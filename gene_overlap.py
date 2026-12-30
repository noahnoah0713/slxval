#!/usr/bin/env python
"""External performance split by how many genes of a pair are SL-labelled in training.

Each clean evaluation pair is assigned to group 2, 1 or 0 by the number of its
genes that occur in the SynLethDB training positives. Within each group a
stratum-stratified AUROC is reported for every score, with a gene-level
bootstrap interval. With --weighting equal (default) it is the mean of the
per-stratum AUROCs; with --weighting comparisons the positive-negative
comparisons of all strata are pooled, so large strata dominate. --exclude
drops studies.
"""

import argparse
import glob
import os
import sys

import numpy as np


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--weighting", choices=["equal", "comparisons"], default="equal")
    p.add_argument("--exclude", default="")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def strat_auc(groups, w, equal=False):
    num = den = 0.0
    per = []
    for y, s, ix in groups:
        ww = w[ix[:, 0]] * w[ix[:, 1]]
        wp, wn = ww * y, ww * (1 - y)
        if wp.sum() == 0 or wn.sum() == 0:
            continue
        order = np.argsort(s, kind="mergesort")
        s_o, wp_o, wn_o = s[order], wp[order], wn[order]
        tie_start = np.searchsorted(s_o, s_o, side="left")
        tie_end = np.searchsorted(s_o, s_o, side="right")
        cn = np.r_[0, np.cumsum(wn_o)]
        below = cn[tie_start]
        ties = cn[tie_end] - cn[tie_start]
        a = np.sum(wp_o * (below + 0.5 * ties))
        d = wp_o.sum() * wn_o.sum()
        num += a
        den += d
        per.append(a / d)
    if equal:
        return np.mean(per) if per else np.nan
    return num / den if den > 0 else np.nan


def main(argv=None):
    args = parse_args(argv)
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    seen = np.zeros(int(t["num_node"][0]), int)
    seen[np.unique(np.asarray(t["train_pos"]).ravel())] = 1
    mats = {}
    for item in args.scores:
        name, path = item.split("=", 1)
        mats[name] = np.load(path, mmap_mode="r")
    data = {g: [] for g in (2, 1, 0)}
    excluded = set(x for x in args.exclude.split(",") if x)
    for f in sorted(glob.glob(os.path.join(args.eval_dir, "*.npz"))):
        if f.endswith("train.npz"):
            continue
        if os.path.splitext(os.path.basename(f))[0].rsplit("_", 1)[1] in excluded:
            continue
        e = np.load(f)
        pos = np.asarray(e["eval_pos"]).reshape(-1, 2)
        neg = np.asarray(e["eval_neg"]).reshape(-1, 2)
        pairs = np.vstack([pos, neg])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        grp = seen[pairs[:, 0]] + seen[pairs[:, 1]]
        for g in data:
            m = grp == g
            if y[m].sum() > 0 and (1 - y[m]).sum() > 0:
                data[g].append((pairs[m], y[m]))
    rows = []
    for g, items in data.items():
        if not items:
            continue
        genes = np.unique(np.concatenate([p.ravel() for p, _ in items]))
        idx = [np.searchsorted(genes, p) for p, _ in items]
        npos = int(sum(y.sum() for _, y in items))
        nneg = int(sum((1 - y).sum() for _, y in items))
        rng = np.random.RandomState(args.seed)
        mults = [np.bincount(rng.randint(0, len(genes), len(genes)), minlength=len(genes)).astype(float)
                 for _ in range(args.boot)]
        for name, mat in mats.items():
            groups = [(y, np.asarray(mat[p[:, 0], p[:, 1]], dtype=np.float64), ix)
                      for (p, y), ix in zip(items, idx)]
            eq = args.weighting == "equal"
            point = strat_auc(groups, np.ones(len(genes)), eq)
            d = np.array([strat_auc(groups, m, eq) for m in mults])
            d = d[np.isfinite(d)]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append((g, name, npos, nneg, len(items), point, lo, hi))
            print("group %d  %-12s pos %5d neg %6d strata %2d  AUROC %.3f [%.3f, %.3f]"
                  % (g, name, npos, nneg, len(items), point, lo, hi), flush=True)
    with open(args.out, "w") as fh:
        fh.write("genes_in_train_pos\tpredictor\tn_pos\tn_neg\tn_strata\tauroc\tlo\thi\n")
        for r in rows:
            fh.write("%d\t%s\t%d\t%d\t%d\t%.6f\t%.6f\t%.6f\n" % r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
