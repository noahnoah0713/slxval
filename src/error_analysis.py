#!/usr/bin/env python
"""Where predictors succeed and fail on the external screens, by pair category.

Every clean evaluation pair is annotated with
  same_group   both genes share an HGNC gene group (proxy for paralog family or complex)
  ppi_edge     an edge of the benchmark PPI matrix
  kg_edge      a gene-gene edge of the benchmark knowledge graph
  coexp_top10  absolute DepMap co-expression in the top decile of the stratum
  deg_top10    summed SynLethDB training degree in the top decile of the stratum

Reported per category, pooled over strata with equal weight:
  enrichment   share of positives and of negatives inside the category
  auroc_in     AUROC of each predictor among pairs inside the category
  top_k        share of each predictor's top-k pairs per stratum that fall inside the
               category, and the hit rate of those top-k pairs inside and outside it
"""

import argparse
import collections
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--meta-table", required=True)
    p.add_argument("--hgnc", required=True)
    p.add_argument("--ppi", required=True)
    p.add_argument("--kg", required=True)
    p.add_argument("--coexp", required=True)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out-prefix", required=True)
    return p.parse_args(argv)


def gene_groups(meta_table, hgnc, n):
    meta = pd.read_csv(meta_table)
    h = pd.read_csv(hgnc, sep="\t", usecols=["hgnc_id", "gene_group_id"], dtype=str)
    g = dict(zip(h.hgnc_id, h.gene_group_id.fillna("")))
    groups = [set() for _ in range(n)]
    for uid, hid in zip(meta.unified_id, meta.hgnc_id):
        if 0 <= uid < n and isinstance(hid, str):
            groups[uid] = set(x for x in g.get(hid, "").split("|") if x)
    return groups


def main(argv=None):
    args = parse_args(argv)
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    n = int(t["num_node"][0])
    deg = np.bincount(np.asarray(t["train_pos"]).ravel(), minlength=n).astype(float)
    groups = gene_groups(args.meta_table, args.hgnc, n)
    ppi = sparse.load_npz(args.ppi).tocsr()
    ppi = ((ppi + ppi.T) > 0).tocsr()
    kg = pd.read_csv(args.kg)
    a, b = kg["unified_id_A"].values, kg["unified_id_B"].values
    keep = (a < n) & (b < n) & (a != b)
    kgm = sparse.csr_matrix((np.ones(keep.sum(), bool), (a[keep], b[keep])), shape=(n, n))
    kgm = ((kgm + kgm.T) > 0).tocsr()
    coexp = np.load(args.coexp, mmap_mode="r")
    mats = {}
    for item in args.scores:
        k, path = item.split("=", 1)
        mats[k] = np.load(path, mmap_mode="r")
    rng = np.random.RandomState(args.seed)
    cats = ["same_group", "ppi_edge", "kg_edge", "coexp_top10", "deg_top10"]
    enrich, auc_rows, top_rows = [], [], []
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
        ce = np.abs(np.asarray(coexp[P[:, 0], P[:, 1]], float))
        dsum = deg[P[:, 0]] + deg[P[:, 1]]
        flags = {
            "same_group": np.array([bool(groups[x] & groups[z]) for x, z in P.tolist()]),
            "ppi_edge": np.asarray(ppi[P[:, 0], P[:, 1]]).ravel().astype(bool),
            "kg_edge": np.asarray(kgm[P[:, 0], P[:, 1]]).ravel().astype(bool),
            "coexp_top10": ce >= np.quantile(ce, 0.9),
            "deg_top10": dsum >= np.quantile(dsum, 0.9),
        }
        tiebreak = rng.rand(len(y))
        scores = {k: np.asarray(m[P[:, 0], P[:, 1]], float) for k, m in mats.items()}
        for c in cats:
            fl = flags[c]
            enrich.append(dict(stratum=name, category=c, pos_share=fl[y == 1].mean(),
                               neg_share=fl[y == 0].mean(), n_pos_in=int(fl[y == 1].sum()),
                               n_neg_in=int(fl[y == 0].sum())))
            for k, s in scores.items():
                inside = fl
                ok_in = inside.sum() > 0 and 0 < y[inside].sum() < inside.sum()
                ok_out = (~inside).sum() > 0 and 0 < y[~inside].sum() < (~inside).sum()
                auc_rows.append(dict(stratum=name, category=c, predictor=k,
                                     auroc_in=roc_auc_score(y[inside], s[inside]) if ok_in else np.nan,
                                     auroc_out=roc_auc_score(y[~inside], s[~inside]) if ok_out else np.nan))
                order = np.lexsort((tiebreak, -s))[:min(args.k, len(y))]
                top_in = fl[order]
                top_rows.append(dict(stratum=name, category=c, predictor=k,
                                     share_in_top=top_in.mean(), share_in_all=fl.mean(),
                                     hit_in=y[order][top_in].mean() if top_in.any() else np.nan,
                                     hit_out=y[order][~top_in].mean() if (~top_in).any() else np.nan,
                                     base_rate=y.mean()))
    en = pd.DataFrame(enrich)
    au = pd.DataFrame(auc_rows)
    tp = pd.DataFrame(top_rows)
    en.to_csv(args.out_prefix + "_enrichment_strata.tsv", sep="\t", index=False, float_format="%.6f")
    au.to_csv(args.out_prefix + "_auroc_strata.tsv", sep="\t", index=False, float_format="%.6f")
    tp.to_csv(args.out_prefix + "_topk_strata.tsv", sep="\t", index=False, float_format="%.6f")
    s1 = en.groupby("category")[["pos_share", "neg_share"]].mean()
    s1["ratio"] = s1.pos_share / s1.neg_share
    s1["strata"] = en.groupby("category").size()
    s2 = au.groupby(["category", "predictor"])[["auroc_in", "auroc_out"]].mean()
    s2["strata_in"] = au.groupby(["category", "predictor"]).auroc_in.count()
    s3 = tp.groupby(["category", "predictor"])[["share_in_top", "share_in_all", "hit_in", "hit_out", "base_rate"]].mean()
    s1.to_csv(args.out_prefix + "_enrichment.tsv", sep="\t", float_format="%.4f")
    s2.to_csv(args.out_prefix + "_auroc.tsv", sep="\t", float_format="%.4f")
    s3.to_csv(args.out_prefix + "_topk.tsv", sep="\t", float_format="%.4f")
    pd.set_option("display.width", 200)
    print(s1.round(3).to_string())
    print(s2.round(3).to_string())
    print(s3.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
