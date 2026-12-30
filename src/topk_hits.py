#!/usr/bin/env python
"""Hit rate among the top-ranked pairs of each external screen.

For every stratum, the clean evaluation pairs (all positives, all negatives)
are ranked by each score and the precision among the top k is compared with
the screen's base rate (hypergeometric upper-tail p-value). Where the study
screened other cell lines, REPLICATE ranks pairs by the other lines' mean
oriented z-score, as in replicate_ceiling.py. Pooled rows sum hits over all
strata with at least --min-pos positives.
"""

import argparse
import collections
import glob
import os
import sys

import numpy as np
from scipy.stats import hypergeom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replicate_ceiling import load_screens, oriented_z, canon


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--original", required=True)
    p.add_argument("--meta-table", required=True)
    p.add_argument("--entities", required=True)
    p.add_argument("--hgnc", default=None)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--k", default="10,50,100")
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from slxval import idmap
    id_map, _, _ = idmap.load_id_map(os.path.dirname(args.meta_table), args.meta_table)
    id_map, _ = idmap.extend_vocabulary(id_map, entities=args.entities, hgnc=args.hgnc,
                                        meta_table=args.meta_table)
    id_map = {k: v for k, v in id_map.items() if v < 9845}

    def to_id(pair):
        a, b = id_map.get(pair[0]), id_map.get(pair[1])
        if a is None or b is None or a == b:
            return None
        return (a, b) if a < b else (b, a)

    screens = load_screens(args.original, to_id)
    oriented = {k: oriented_z(v)[0] for k, v in screens.items()}
    by_study = collections.defaultdict(list)
    for study, cell in screens:
        by_study[study].append(cell)
    mats = {}
    for item in args.scores:
        name, path = item.split("=", 1)
        mats[name] = np.load(path, mmap_mode="r")
    ks = [int(x) for x in args.k.split(",")]
    rng = np.random.RandomState(args.seed)
    rows = []
    pooled = collections.defaultdict(lambda: [0, 0, 0, 0])
    for f in sorted(glob.glob(os.path.join(args.eval_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if name == "train":
            continue
        e = np.load(f)
        pos = np.asarray(e["eval_pos"]).reshape(-1, 2)
        neg = np.asarray(e["eval_neg"]).reshape(-1, 2)
        if len(pos) < args.min_pos:
            continue
        pairs = np.vstack([pos, neg])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        tiebreak = rng.rand(len(y))
        vals = {m: np.asarray(mat[pairs[:, 0], pairs[:, 1]], dtype=np.float64)
                for m, mat in mats.items()}
        cell, study = name.rsplit("_", 1)
        others = [c for c in by_study.get(study, [])
                  if c.lower().replace("-", "") != cell]
        if others:
            zs = [oriented[(study, c)] for c in others]
            rep = np.array([np.mean([z[tuple(p)] for z in zs if tuple(p) in z])
                            if any(tuple(p) in z for z in zs) else np.nan
                            for p in pairs.tolist()])
            if np.isfinite(rep).mean() > 0.95:
                vals["REPLICATE"] = np.where(np.isfinite(rep), rep, np.nanmin(rep) - 1)
        base = y.mean()
        for m, s in vals.items():
            order = np.lexsort((tiebreak, -s))
            for k in ks:
                if k > len(y):
                    continue
                hits = int(y[order[:k]].sum())
                p = hypergeom.sf(hits - 1, len(y), int(y.sum()), k)
                rows.append((name, m, k, len(pos), len(neg), base, hits, hits / float(k),
                             hits / float(k) / base, p))
                acc = pooled[(m, k)]
                acc[0] += hits
                acc[1] += k
                acc[2] += base * k
                acc[3] += 1
    with open(args.out, "w") as fh:
        fh.write("stratum\tpredictor\tk\tn_pos\tn_neg\tbase_rate\thits\tprecision\tenrichment\tp_hypergeom\n")
        for r in rows:
            fh.write("%s\t%s\t%d\t%d\t%d\t%.6f\t%d\t%.6f\t%.4f\t%.4g\n" % r)
        for (m, k), (h, n, exp, cnt) in sorted(pooled.items()):
            fh.write("POOLED_%d_strata\t%s\t%d\t\t\t%.6f\t%d\t%.6f\t%.4f\t\n" % (
                cnt, m, k, exp / n, h, h / float(n), h / exp))
            if k == 100:
                print("pooled top-%d over %2d strata  %-10s hits %4d / %5d  expected %.1f  enrichment %.2f"
                      % (k, cnt, m, h, n, exp, h / exp), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
