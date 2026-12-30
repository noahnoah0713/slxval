#!/usr/bin/env python
"""Top-ranked retrieval of screen hits compared with the degree baseline.

For every stratum of an evaluation directory, the clean pairs (positives and
negatives) are ranked by each score and the number of positives among the top
--fractions of pairs is counted, in two ways:

  global    top fraction of all pairs
  matched   top fraction within each of --bins quantile bins of the summed
            SynLethDB training degree, so every bin contributes the same share
            of selections and degree cannot drive the ranking between bins

Each count is reported with the random expectation (selections x base rate),
the fold over random, and the difference from the baseline score (DEG by
default) with a gene-level bootstrap interval.  Ties are broken at random.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--baseline", default="DEG")
    p.add_argument("--fractions", default="0.01,0.05")
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def selections(score, tie, bin_id, frac, matched):
    n = len(score)
    if not matched:
        k = max(1, int(round(frac * n)))
        order = np.lexsort((tie, -score))
        sel = np.zeros(n, bool)
        sel[order[:k]] = True
        return sel
    sel = np.zeros(n, bool)
    for b in np.unique(bin_id):
        idx = np.where(bin_id == b)[0]
        k = max(1, int(round(frac * len(idx))))
        order = idx[np.lexsort((tie[idx], -score[idx]))]
        sel[order[:k]] = True
    return sel


def main(argv=None):
    args = parse_args(argv)
    fracs = [float(x) for x in args.fractions.split(",")]
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    n = int(t["num_node"][0])
    deg = np.bincount(np.asarray(t["train_pos"]).ravel(), minlength=n).astype(float)
    mats = {}
    for item in args.scores:
        k, path = item.split("=", 1)
        mats[k] = np.load(path, mmap_mode="r")
    if args.baseline not in mats:
        raise SystemExit("baseline %s not among --scores" % args.baseline)
    rng = np.random.RandomState(args.seed)
    rows = []
    for f in sorted(glob.glob(os.path.join(args.eval_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if name == "train":
            continue
        e = np.load(f)
        pos = np.asarray(e["eval_pos"]).reshape(-1, 2)
        neg = np.asarray(e["eval_neg"]).reshape(-1, 2)
        if len(pos) < args.min_pos or len(neg) == 0:
            continue
        P = np.vstack([pos, neg])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        dsum = deg[P[:, 0]] + deg[P[:, 1]]
        edges = np.unique(np.quantile(dsum, np.linspace(0, 1, args.bins + 1)))
        bin_id = np.clip(np.searchsorted(edges, dsum, side="right") - 1, 0, max(len(edges) - 2, 0))
        tie = rng.rand(len(y))
        genes, inv = np.unique(P.ravel(), return_inverse=True)
        inv = inv.reshape(-1, 2)
        mults = np.stack([np.bincount(rng.randint(0, len(genes), len(genes)),
                                      minlength=len(genes)).astype(np.float32)
                          for _ in range(args.boot)])

        def boot_precision(sel):
            idx = np.where(sel)[0]
            w = mults[:, inv[idx, 0]] * mults[:, inv[idx, 1]]
            return (w @ y[idx]) / np.maximum(w.sum(axis=1), 1e-12)
        scores = {k: np.asarray(m[P[:, 0], P[:, 1]], float) for k, m in mats.items()}
        for frac in fracs:
            for matched in (False, True):
                sel = {k: selections(s, tie, bin_id, frac, matched) for k, s in scores.items()}
                base_sel = sel[args.baseline]
                base_boot = boot_precision(base_sel)
                for k, s in sel.items():
                    hits = int(y[s].sum())
                    k_sel = int(s.sum())
                    expected = k_sel * y.mean()
                    diff = hits - int(y[base_sel].sum())
                    boot = boot_precision(s) - base_boot
                    rows.append(dict(stratum=name, fraction=frac,
                                     selection="matched" if matched else "global",
                                     predictor=k, selected=k_sel, hits=hits,
                                     expected=expected, fold=hits / expected if expected else np.nan,
                                     precision=hits / k_sel if k_sel else np.nan,
                                     hits_minus_baseline=diff,
                                     precision_diff=hits / k_sel - y[base_sel].mean(),
                                     precision_diff_lo=np.percentile(boot, 2.5),
                                     precision_diff_hi=np.percentile(boot, 97.5)))
        print("%s: %d positives, %d negatives" % (name, len(pos), len(neg)), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(args.out, sep="\t", index=False, float_format="%.6f")
    pd.set_option("display.width", 200)
    view = out[out.fraction == fracs[0]][["stratum", "selection", "predictor", "hits", "expected",
                                          "fold", "hits_minus_baseline", "precision_diff_lo",
                                          "precision_diff_hi"]]
    print(view.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
