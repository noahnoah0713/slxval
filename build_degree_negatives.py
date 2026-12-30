#!/usr/bin/env python
"""Replace random training and validation negatives with degree-preserving ones.

Negatives are drawn so that the distribution of pair degree (sum of the two
genes' degrees among training positives) matches the positives exactly within
quantile bins: genes are proposed with probability proportional to
degree**alpha and a proposal is kept only while its bin still needs negatives. Known positives, all
SLKB-tested pairs and self-pairs are excluded. Evaluation strata are copied
unchanged.
"""

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--alpha", type=float, default=1.5)
    p.add_argument("--max-rounds", type=int, default=400)
    return p.parse_args(argv)


def pairs(a):
    return set(map(tuple, np.asarray(a).reshape(-1, 2).tolist()))


def as_array(s):
    return np.asarray(sorted(s), dtype=np.int64).reshape(-1, 2)


def main(argv=None):
    args = parse_args(argv)
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    tr_pos, va_pos = pairs(t["train_pos"]), pairs(t["valid_pos"])
    n = int(t["num_node"][0])
    forbidden = set(tr_pos) | set(va_pos)
    for f in glob.glob(os.path.join(args.eval_dir, "*.npz")):
        if os.path.basename(f) == "train.npz":
            continue
        e = np.load(f)
        for k in e.files:
            forbidden |= pairs(e[k])
    deg = np.bincount(np.asarray(t["train_pos"]).reshape(-1, 2).ravel(), minlength=n).astype(float)
    genes = np.flatnonzero(deg)
    prob = deg[genes] ** args.alpha
    prob /= prob.sum()
    rng = np.random.RandomState(args.seed)

    def fill(pos_set, taken):
        pa = as_array(pos_set)
        dp = deg[pa[:, 0]] + deg[pa[:, 1]]
        edges = np.unique(np.quantile(dp, np.linspace(0, 1, args.bins + 1)))
        edges[-1] = np.inf
        quota = np.bincount(np.clip(np.searchsorted(edges, dp, side="right") - 1, 0,
                                    len(edges) - 2), minlength=len(edges) - 1)
        got = np.zeros_like(quota)
        out = set()
        for _ in range(args.max_rounds):
            if (got >= quota).all():
                break
            a = rng.choice(genes, size=200000, p=prob)
            b = rng.choice(genes, size=200000, p=prob)
            d = deg[a] + deg[b]
            bins = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, len(edges) - 2)
            for x, y, k in zip(a.tolist(), b.tolist(), bins.tolist()):
                if got[k] >= quota[k] or x == y:
                    continue
                q = (x, y) if x < y else (y, x)
                if q in forbidden or q in taken or q in out:
                    continue
                out.add(q)
                got[k] += 1
        return out, quota, got

    tr_neg, q1, g1 = fill(tr_pos, set())
    va_neg, q2, g2 = fill(va_pos, tr_neg)
    print("train bins filled %d/%d, valid bins filled %d/%d"
          % (int((g1 >= q1).sum()), len(q1), int((g2 >= q2).sum()), len(q2)))

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(args.out_dir, "train.npz"),
                        train_pos=t["train_pos"], valid_pos=t["valid_pos"],
                        train_neg=as_array(tr_neg), valid_neg=as_array(va_neg),
                        num_node=t["num_node"])
    for f in glob.glob(os.path.join(args.eval_dir, "*")):
        if os.path.basename(f) != "train.npz" and os.path.isfile(f):
            shutil.copy(f, args.out_dir)

    def pair_deg(s):
        a = as_array(s)
        return deg[a[:, 0]] + deg[a[:, 1]]

    old = pairs(t["train_neg"])
    report = {"n_train_neg": len(tr_neg), "n_valid_neg": len(va_neg),
              "median_pair_degree_pos": float(np.median(pair_deg(tr_pos))),
              "median_pair_degree_neg_new": float(np.median(pair_deg(tr_neg))),
              "median_pair_degree_neg_random": float(np.median(pair_deg(old))),
              "mean_pair_degree_pos": float(pair_deg(tr_pos).mean()),
              "mean_pair_degree_neg_new": float(pair_deg(tr_neg).mean()),
              "mean_pair_degree_neg_random": float(pair_deg(old).mean())}
    with open(os.path.join(args.out_dir, "degree_negatives.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
