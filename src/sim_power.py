#!/usr/bin/env python
"""Power and null calibration of the study-level matched meta-analysis.

Synthetic predictors are scored through study_meta.py unchanged. Each one is
pure pair-level noise (a deterministic hash of the pair and the replicate)
shifted by delta for pairs that are clean positives in any stratum, with
delta = sqrt(2) * Phi^-1(target AUROC). The noise is independent of gene
degree, so the planted signal is pair-specific. target 0.5 is the null.
For each target the pooled matched AUROC, its 95% interval and the share of
replicates whose interval excludes 0.5 (and whose difference from DEG
excludes 0) are reported.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import study_meta


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--deg", required=True)
    p.add_argument("--targets", default="0.5,0.52,0.55,0.6")
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--boot", type=int, default=200)
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def mix(x):
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


class SimMatrix(object):
    def __init__(self, positives, delta, rep):
        self.pos, self.delta, self.rep = positives, delta, np.uint64(rep + 1)

    def __getitem__(self, key):
        a = np.asarray(key[0], dtype=np.uint64)
        b = np.asarray(key[1], dtype=np.uint64)
        h = mix(a * np.uint64(1000003) + b * np.uint64(19260817) + self.rep * np.uint64(998244353))
        u = (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)
        z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
        lab = np.fromiter(((int(x), int(y)) in self.pos for x, y in zip(a, b)), bool, len(a))
        return z + self.delta * lab


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.work, exist_ok=True)
    pos = set()
    for f in glob.glob(os.path.join(args.eval_dir, "*.npz")):
        if f.endswith("train.npz"):
            continue
        pos |= set(map(tuple, np.asarray(np.load(f)["eval_pos"]).reshape(-1, 2).tolist()))
    targets = [float(x) for x in args.targets.split(",")]
    sims = {}
    for t in targets:
        for r in range(args.reps):
            sims["SIM_%.3f_%03d" % (t, r)] = SimMatrix(pos, np.sqrt(2) * norm.ppf(t), r)
    real = study_meta.load_matrix
    study_meta.load_matrix = lambda p: sims[p] if p in sims else real(p)
    study = os.path.join(args.work, "sim_study.tsv")
    meta = os.path.join(args.work, "sim_meta.tsv")
    study_meta.main(["--eval-dir", args.eval_dir, "--scores", "DEG=" + args.deg]
                    + ["%s=%s" % (k, k) for k in sims]
                    + ["--boot", str(args.boot), "--out-study", study, "--out-meta", meta])
    m = pd.read_csv(meta, sep="\t")
    m = m[(m.analysis == "matched") & m.model.str.startswith("SIM_")]
    m["target"] = m.model.str.split("_").str[1].astype(float)
    rows = []
    for t, g in m.groupby("target"):
        a = g[g.quantity == "auroc"]
        d = g[g.quantity == "diff_vs_base"]
        rows.append(dict(target=t, reps=len(a), mean_pooled=a.pooled.mean(),
                         mean_lo=a.lo.mean(), mean_hi=a.hi.mean(),
                         excl_05=(a.lo > 0.5).mean(), excl_05_below=(a.hi < 0.5).mean(),
                         diff_excl_0=(d.lo > 0).mean(),
                         covers_target=((a.lo <= t) & (a.hi >= t)).mean()))
    out = pd.DataFrame(rows)
    out.to_csv(args.out, sep="\t", index=False)
    print(out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
