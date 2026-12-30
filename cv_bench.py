#!/usr/bin/env python
"""Gene-level baselines under the benchmark's CV1/CV2/CV3 split protocols.

Splits follow SL_benchmark preprocess.py with random negatives at 1:1 and
5-fold KFold (random_state 123):
  CV1  pairs are split at random;
  CV2  genes are split, test pairs have one training gene and one test gene;
  CV3  genes are split, test pairs have both genes in the test fold.
Negatives are drawn uniformly from non-SL pairs inside the same gene blocks.

Baselines that use no pair-specific information:
  GENE_EFFECT  additive L2 logistic model on one-hot genes fitted to the
               training pairs (unseen genes get zero effect);
  DEG          sum of the two genes' SL degrees in the training positives;
  PPI_DEG      sum of PPI degrees (no SL labels);
  KG_DEG       sum of knowledge-graph degrees (no SL labels).
Mean AUROC over folds is written next to the published values.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gene_effects import fit_predict


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", required=True)
    p.add_argument("--ppi", required=True)
    p.add_argument("--kg", required=True)
    p.add_argument("--published", required=True)
    p.add_argument("--num-node", type=int, default=9845)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def sample_neg(rng, rows, cols, pos_set, k, same_block):
    out = set()
    rows, cols = np.asarray(rows), np.asarray(cols)
    while len(out) < k:
        a = rows[rng.randint(0, len(rows), 4 * k)]
        b = cols[rng.randint(0, len(cols), 4 * k)]
        for x, y in zip(a.tolist(), b.tolist()):
            if x == y:
                continue
            p = (x, y) if x < y else (y, x)
            if p in pos_set or p in out:
                continue
            out.add(p)
            if len(out) >= k:
                break
    return np.asarray(sorted(out), dtype=np.int64)


def splits(pos, n, folds, seed, mode):
    rng = np.random.RandomState(seed)
    pos_set = set(map(tuple, pos.tolist()))
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    if mode == "CV1":
        for tr, te in kf.split(pos):
            trp, tep = pos[tr], pos[te]
            allg = np.arange(n)
            neg = sample_neg(rng, allg, allg, pos_set, len(tr) + len(te), True)
            perm = rng.permutation(len(neg))
            yield trp, neg[perm[:len(tr)]], tep, neg[perm[len(tr):]]
        return
    for trg, teg in kf.split(np.arange(n)):
        is_tr = np.zeros(n, bool)
        is_tr[trg] = True
        a, b = is_tr[pos[:, 0]], is_tr[pos[:, 1]]
        trp = pos[a & b]
        tep = pos[a ^ b] if mode == "CV2" else pos[~a & ~b]
        trn = sample_neg(rng, trg, trg, pos_set, len(trp), True)
        if mode == "CV2":
            ten = sample_neg(rng, trg, teg, pos_set, len(tep), False)
        else:
            ten = sample_neg(rng, teg, teg, pos_set, len(tep), True)
        yield trp, trn, tep, ten


def main(argv=None):
    args = parse_args(argv)
    n = args.num_node
    lab = pd.read_csv(args.labels)
    pos = np.sort(lab[["unified_id_A", "unified_id_B"]].values.astype(np.int64), axis=1)
    pos = np.unique(pos[pos[:, 0] != pos[:, 1]], axis=0)
    ppi = sparse.load_npz(args.ppi).tocsr()
    ppi = ((ppi + ppi.T) > 0).astype(np.float32)
    ppi.setdiag(0)
    ppi_deg = np.asarray(ppi.sum(axis=1)).ravel()[:n]
    kg = pd.read_csv(args.kg)
    kg_deg = np.zeros(n)
    for c in ["unified_id_A", "unified_id_B"]:
        v = kg[c].values
        v = v[v < n]
        kg_deg += np.bincount(v, minlength=n)[:n]
    rows = []
    for mode in ["CV1", "CV2", "CV3"]:
        res = {k: [] for k in ["GENE_EFFECT", "DEG", "PPI_DEG", "KG_DEG"]}
        for f, (trp, trn, tep, ten) in enumerate(splits(pos, n, args.folds, args.seed, mode)):
            tr = np.vstack([trp, trn])
            ty = np.r_[np.ones(len(trp)), np.zeros(len(trn))]
            te = np.vstack([tep, ten])
            yy = np.r_[np.ones(len(tep)), np.zeros(len(ten))]
            deg = np.bincount(trp.ravel(), minlength=n).astype(float)
            res["GENE_EFFECT"].append(roc_auc_score(yy, fit_predict(tr, ty, te, args.C)))
            res["DEG"].append(roc_auc_score(yy, deg[te[:, 0]] + deg[te[:, 1]]))
            res["PPI_DEG"].append(roc_auc_score(yy, ppi_deg[te[:, 0]] + ppi_deg[te[:, 1]]))
            res["KG_DEG"].append(roc_auc_score(yy, kg_deg[te[:, 0]] + kg_deg[te[:, 1]]))
            print("%s fold %d train %d+%d test %d+%d  %s" % (
                mode, f, len(trp), len(trn), len(tep), len(ten),
                "  ".join("%s %.3f" % (k, v[-1]) for k, v in res.items())), flush=True)
        for k, v in res.items():
            rows.append(dict(cv=mode, predictor=k, auroc=np.mean(v), sd=np.std(v), folds=len(v)))
    pub = pd.read_csv(args.published)
    pub = pub[pub["NSM"] == "random"]
    for _, r in pub.iterrows():
        for mode in ["CV1", "CV2", "CV3"]:
            rows.append(dict(cv=mode, predictor="published_" + r["Model"],
                             auroc=r["%s,1,AUROC" % mode], sd=np.nan, folds=np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(args.out, sep="\t", index=False)
    print(out.pivot(index="predictor", columns="cv", values="auroc").round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
