#!/usr/bin/env python
"""Agreement of SL calls for the same gene pair across independent SLKB studies.

A pair is SL in a study if any of its cell lines called it SL (clean or leaked
positives) and non-SL if it was tested there and never called. For every pair
tested by at least two studies, each study's call is predicted by the mean call
of the other studies. AUROC, raw agreement and Cohen's kappa are reported with
gene-level bootstrap intervals, overall and per study pair.
"""

import argparse
import collections
import glob
import itertools
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def load_calls(eval_dir):
    lab = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(eval_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if name == "train":
            continue
        e = np.load(f)
        study = name.rsplit("_", 1)[1]
        pos = set(map(tuple, np.vstack([np.asarray(e[k]).reshape(-1, 2)
                                        for k in ["eval_pos", "eval_pos_leaked"]]).tolist()))
        neg = set(map(tuple, np.vstack([np.asarray(e[k]).reshape(-1, 2)
                                        for k in ["eval_neg", "eval_neg_conflict"]]).tolist()))
        for p in pos:
            lab[p][study] = 1
        for p in neg - pos:
            lab[p].setdefault(study, 0)
    return {p: d for p, d in lab.items() if len(d) >= 2}


def observations(lab, keep=None):
    pairs, x, y = [], [], []
    for p, d in lab.items():
        studies = [s for s in d if keep is None or s in keep]
        if len(studies) < 2:
            continue
        for s in studies:
            pairs.append(p)
            x.append(np.mean([d[t] for t in studies if t != s]))
            y.append(d[s])
    return np.asarray(pairs).reshape(-1, 2), np.asarray(x, float), np.asarray(y, float)


def stats(x, y, w=None):
    w = np.ones(len(y)) if w is None else w
    if w[y == 1].sum() == 0 or w[y == 0].sum() == 0:
        return np.nan, np.nan, np.nan
    auc = roc_auc_score(y, x, sample_weight=w)
    a = (x > 0.5).astype(float)
    sw = w.sum()
    po = np.sum(w * (a == y)) / sw
    pa, py = np.sum(w * a) / sw, np.sum(w * y) / sw
    pe = pa * py + (1 - pa) * (1 - py)
    kappa = (po - pe) / (1 - pe) if pe < 1 else np.nan
    return auc, po, kappa


def boot(pairs, x, y, n, seed):
    genes = np.unique(pairs.ravel())
    ix = np.searchsorted(genes, pairs)
    rng = np.random.RandomState(seed)
    out = np.full((n, 3), np.nan)
    for b in range(n):
        m = np.bincount(rng.randint(0, len(genes), len(genes)), minlength=len(genes)).astype(float)
        out[b] = stats(x, y, m[ix[:, 0]] * m[ix[:, 1]])
    return out


def main(argv=None):
    args = parse_args(argv)
    lab = load_calls(args.eval_dir)
    rows = []
    groups = [("ALL", None)]
    counts = collections.Counter()
    for d in lab.values():
        for a, b in itertools.combinations(sorted(d), 2):
            counts[(a, b)] += 1
    groups += [("%s|%s" % k, set(k)) for k, c in counts.most_common() if c >= 20]
    for name, keep in groups:
        pairs, x, y = observations(lab, keep)
        if len(y) == 0 or y.min() == y.max():
            continue
        point = stats(x, y)
        d = boot(pairs, x, y, args.boot, args.seed)
        ci = [np.nanpercentile(d[:, i], [2.5, 97.5]) for i in range(3)]
        n_pairs = len(np.unique(pairs, axis=0))
        rows.append((name, n_pairs, len(y), y.mean(), point[0], ci[0][0], ci[0][1],
                     point[1], ci[1][0], ci[1][1], point[2], ci[2][0], ci[2][1]))
        print("%-20s pairs %4d obs %5d base %.3f  AUROC %.3f [%.3f, %.3f]  kappa %.3f [%.3f, %.3f]"
              % (name, n_pairs, len(y), y.mean(), point[0], ci[0][0], ci[0][1],
                 point[2], ci[2][0], ci[2][1]), flush=True)
    with open(args.out, "w") as fh:
        fh.write("group\tn_pairs\tn_obs\tbase_rate\tauroc\tauroc_lo\tauroc_hi\t"
                 "agreement\tagree_lo\tagree_hi\tkappa\tkappa_lo\tkappa_hi\n")
        for r in rows:
            fh.write("%s\t%d\t%d\t" % r[:3] + "\t".join("%.6f" % v for v in r[3:]) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
