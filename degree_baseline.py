#!/usr/bin/env python
"""Gene-popularity baseline: score a pair by how often its genes occur in training.

Writes a score matrix in the same format as a trained model, so it can be
evaluated with analyze_scores.py, and reports how closely each model's scores
track this baseline on every evaluation set.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

PRIMARY = ["k562_30033366", "jurkat_30033366", "22rv1_36060092"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="*", default=[],
                   help="name=path pairs of saved score matrices")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    train = np.load(os.path.join(args.eval_dir, "train.npz"))
    tp = np.asarray(train["train_pos"]).reshape(-1, 2)
    n = int(train["num_node"][0])
    deg = np.bincount(tp.ravel(), minlength=n).astype(np.float32)
    print("training positives %d, genes with degree>0: %d, max degree %d, "
          "median degree of genes with degree>0: %.0f"
          % (len(tp), int((deg > 0).sum()), int(deg.max()),
             float(np.median(deg[deg > 0]))))

    score = deg[:, None] + deg[None, :]
    np.save(args.out, score)
    print("baseline score matrix -> %s" % args.out)

    models = {}
    for item in args.models:
        name, path = item.split("=", 1)
        models[name] = np.load(path, mmap_mode="r")

    print()
    print("%-18s %-10s %9s %9s %9s %s" % (
        "stratum", "set", "deg_pos", "deg_neg", "MWU p",
        "  ".join("rho(%s,deg)" % m for m in models)))
    names = PRIMARY + sorted(
        os.path.splitext(os.path.basename(f))[0]
        for f in glob.glob(os.path.join(args.eval_dir, "*_34857952.npz")))
    for name in ["synlethdb_valid"] + names:
        if name == "synlethdb_valid":
            pos = np.asarray(train["valid_pos"]).reshape(-1, 2)
            neg = np.asarray(train["valid_neg"]).reshape(-1, 2)
        else:
            path = os.path.join(args.eval_dir, name + ".npz")
            if not os.path.exists(path):
                continue
            e = np.load(path)
            pos = np.asarray(e["eval_pos"]).reshape(-1, 2)
            neg = np.asarray(e["eval_neg"]).reshape(-1, 2)
        if len(pos) < 15 or len(neg) == 0:
            continue
        dp = deg[pos[:, 0]] + deg[pos[:, 1]]
        dn = deg[neg[:, 0]] + deg[neg[:, 1]]
        p = mannwhitneyu(dp, dn).pvalue
        both = np.vstack([pos, neg])
        b = deg[both[:, 0]] + deg[both[:, 1]]
        rhos = []
        for m in models.values():
            s = np.asarray(m[both[:, 0], both[:, 1]], dtype=np.float64)
            rhos.append(spearmanr(s, b).correlation)
        print("%-18s %-10s %9.1f %9.1f %9.1e %s" % (
            name, "pos/neg", float(np.median(dp)), float(np.median(dn)), p,
            "  ".join("%13.3f" % r for r in rhos)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
