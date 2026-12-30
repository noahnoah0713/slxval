#!/usr/bin/env python
"""Prediction of SPIDR SL pairs that reproduce in a second cell line.

Fielden et al. 2025, Supplementary Table 4, re-screened RPE-1 hits in K562 and
HeLa.  Among the clean RPE-1 positives of the SPIDR evaluation set that were
re-screened, a pair is
  shared         GEMINI score at or below --cutoff in the other line
  line_specific  GEMINI score above --cutoff in the other line
Each group is scored against the clean RPE-1 negatives, unmatched and matched
on the summed SynLethDB training degree, with a gene-level bootstrap.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cellline_dependence import wauc
from matched_eval import weights as match_weights
from slxval import idmap

NUM_NODE = 9845


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table4", required=True)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--meta-table", required=True)
    p.add_argument("--entities", default=None)
    p.add_argument("--hgnc", default=None)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--cutoff", type=float, default=-1.0)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    id_map, _, _ = idmap.load_id_map(os.path.dirname(args.meta_table), args.meta_table)
    if args.entities or args.hgnc:
        id_map, _ = idmap.extend_vocabulary(id_map, entities=args.entities, hgnc=args.hgnc,
                                            meta_table=args.meta_table)
    model_map = {k: v for k, v in id_map.items() if v < NUM_NODE}
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    deg = np.bincount(np.asarray(t["train_pos"]).ravel(), minlength=NUM_NODE).astype(float)
    name = [f for f in os.listdir(args.eval_dir) if f.endswith(".npz") and f != "train.npz"][0]
    e = np.load(os.path.join(args.eval_dir, name))
    clean_pos = set(map(tuple, np.asarray(e["eval_pos"]).reshape(-1, 2).tolist()))
    neg = np.asarray(e["eval_neg"]).reshape(-1, 2)
    tab = pd.read_excel(args.table4)
    rows, counts = [], []
    for line, col in (("K562", "K562_GEMINI_score_sens"), ("HeLa", "Hela_GEMINI_score_sens")):
        groups = {"shared": [], "line_specific": []}
        for combo, score in zip(tab["gene_combination"], tab[col]):
            g1, g2 = combo.split(";")
            mapped, _ = idmap.map_pairs([(g1, g2)], model_map)
            if not mapped or mapped[0] not in clean_pos:
                continue
            groups["shared" if score <= args.cutoff else "line_specific"].append(mapped[0])
        counts.append({"line": line, "shared": len(groups["shared"]),
                       "line_specific": len(groups["line_specific"])})
        print(counts[-1], flush=True)
        if min(len(v) for v in groups.values()) < 50:
            continue
        for g, plist in groups.items():
            pos = np.asarray(plist, dtype=np.int64)
            genes = np.unique(np.r_[pos.ravel(), neg.ravel()])
            ip, iN = np.searchsorted(genes, pos), np.searchsorted(genes, neg)
            keep, wn_m = match_weights(deg[pos[:, 0]] + deg[pos[:, 1]],
                                       deg[neg[:, 0]] + deg[neg[:, 1]], args.bins)
            rng = np.random.RandomState(args.seed)
            mults = [np.ones(len(genes))] + [
                np.bincount(rng.randint(0, len(genes), len(genes)), minlength=len(genes)).astype(float)
                for _ in range(args.boot)]
            for item in args.scores:
                k, path = item.split("=", 1)
                m = np.load(path, mmap_mode="r")
                sp = np.asarray(m[pos[:, 0], pos[:, 1]], float)
                sn = np.asarray(m[neg[:, 0], neg[:, 1]], float)
                for an in ("unmatched", "matched"):
                    draws = []
                    for mu in mults:
                        wp = mu[ip[:, 0]] * mu[ip[:, 1]]
                        wn = mu[iN[:, 0]] * mu[iN[:, 1]]
                        if an == "matched":
                            wp, wn = wp * keep, wn * wn_m
                        draws.append(wauc(sp, sn, wp, wn))
                    d = np.asarray(draws[1:])
                    d = d[np.isfinite(d)]
                    rows.append((line, g, k, an, len(pos), draws[0],
                                 np.percentile(d, 2.5), np.percentile(d, 97.5)))
                print("%-5s %-13s %-12s matched %.3f [%.3f, %.3f]" % (line, g, k, *rows[-1][5:]),
                      flush=True)
    out = pd.DataFrame(rows, columns=["other_line", "group", "predictor", "analysis", "n_pos",
                                      "auroc", "lo", "hi"])
    out.to_csv(args.out, sep="\t", index=False, float_format="%.6f")
    pd.DataFrame(counts).to_csv(os.path.splitext(args.out)[0] + "_counts.tsv", sep="\t", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
