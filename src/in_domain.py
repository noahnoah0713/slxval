#!/usr/bin/env python
"""How much of a screen's SL calls can be learned from the same screen.

Within each stratum (clean positives and negatives, negatives subsampled to at
most --neg-ratio times the positives), models are trained and tested with three
5-fold splits:
  random   pairs split at random (genes shared between train and test)
  cv2      genes split; test pairs have exactly one gene from the held-out fold
  cv3      genes split; test pairs have both genes from the held-out fold
Models:
  GENE_ADD        additive one-hot gene model (unseen genes get zero effect)
  GENE_FEAT       gradient boosting on gene-level features (PPI and KG degree,
                  SynLethDB training degree, mean absolute co-expression) of
                  the two genes, as min and max
  PAIR_FEAT       gradient boosting on pair features (co-expression and
                  co-essentiality, signed and absolute, same HGNC gene group)
  PAIR_FEAT_NET   PAIR_FEAT plus PPI edge, shared PPI neighbours and KG edge
AUROC is computed within each test fold and averaged over folds (weighted by the
number of test pairs), so fold-specific offsets cannot create signal.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gene_effects import fit_predict
from error_analysis import gene_groups


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--meta-table", required=True)
    p.add_argument("--hgnc", required=True)
    p.add_argument("--ppi", required=True)
    p.add_argument("--kg", required=True)
    p.add_argument("--coexp", required=True)
    p.add_argument("--coess", required=True)
    p.add_argument("--min-pos", type=int, default=50)
    p.add_argument("--neg-ratio", type=int, default=10)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--strata", nargs="*", default=None)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def hgb(seed):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)


def main(argv=None):
    args = parse_args(argv)
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    n = int(t["num_node"][0])
    sdeg = np.bincount(np.asarray(t["train_pos"]).ravel(), minlength=n).astype(float)
    groups = gene_groups(args.meta_table, args.hgnc, n)
    ppi = sparse.load_npz(args.ppi).tocsr()
    ppi = ((ppi + ppi.T) > 0).astype(np.float32).tocsr()
    pdeg = np.asarray(ppi.sum(axis=1)).ravel()
    kg = pd.read_csv(args.kg)
    a, b = kg["unified_id_A"].values, kg["unified_id_B"].values
    keep = (a < n) & (b < n) & (a != b)
    kdeg = np.bincount(a[keep], minlength=n)[:n] + np.bincount(b[keep], minlength=n)[:n]
    kgm = sparse.csr_matrix((np.ones(keep.sum(), bool), (a[keep], b[keep])), shape=(n, n))
    kgm = ((kgm + kgm.T) > 0).tocsr()
    coexp = np.load(args.coexp, mmap_mode="r")
    coess = np.load(args.coess, mmap_mode="r")
    rng = np.random.RandomState(args.seed)
    rows = []
    for f in sorted(glob.glob(os.path.join(args.eval_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if name == "train":
            continue
        e = np.load(f)
        pos = np.asarray(e["eval_pos"]).reshape(-1, 2)
        neg = np.asarray(e["eval_neg"]).reshape(-1, 2)
        if len(pos) >= args.min_pos and len(neg) > args.neg_ratio * len(pos):
            sub = rng.choice(len(neg), args.neg_ratio * len(pos), replace=False)
        else:
            sub = None
        if args.strata is not None and name not in args.strata:
            continue
        if len(pos) < args.min_pos:
            continue
        if sub is not None:
            neg = neg[sub]
        P = np.vstack([pos, neg])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        x0, x1 = P[:, 0], P[:, 1]
        genes = np.unique(P.ravel())
        mean_abs = {g: float(np.nanmean(np.abs(np.asarray(coexp[g, genes], float)))) for g in genes}
        ga = np.c_[pdeg[x0], kdeg[x0], sdeg[x0], [mean_abs[g] for g in x0]]
        gb = np.c_[pdeg[x1], kdeg[x1], sdeg[x1], [mean_abs[g] for g in x1]]
        X_gene = np.c_[np.minimum(ga, gb), np.maximum(ga, gb)]
        ce = np.asarray(coexp[x0, x1], float)
        cs = np.asarray(coess[x0, x1], float)
        same = np.array([bool(groups[p] & groups[q]) for p, q in P.tolist()], float)
        X_pair = np.c_[ce, np.abs(ce), cs, np.abs(cs), same]
        edge = np.asarray(ppi[x0, x1]).ravel()
        shared = np.asarray(ppi[x0].multiply(ppi[x1]).sum(axis=1)).ravel()
        kedge = np.asarray(kgm[x0, x1]).ravel().astype(float)
        X_net = np.c_[X_pair, edge, shared, kedge]
        splits = {}
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        splits["random"] = [(tr, te) for tr, te in skf.split(P, y)]
        gfold = np.empty(n, int)
        kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        for i, (_, te) in enumerate(kf.split(genes)):
            gfold[genes[te]] = i
        fa, fb = gfold[x0], gfold[x1]
        for kind in ("cv2", "cv3"):
            sp = []
            for i in range(args.folds):
                tr = np.where((fa != i) & (fb != i))[0]
                if kind == "cv3":
                    te = np.where((fa == i) & (fb == i))[0]
                else:
                    te = np.where((fa == i) ^ (fb == i))[0]
                sp.append((tr, te))
            splits[kind] = sp
        for kind, sp in splits.items():
            fold_auc = {m: [] for m in ("GENE_ADD", "GENE_FEAT", "PAIR_FEAT", "PAIR_FEAT_NET")}
            n_test = {m: [0, 0] for m in fold_auc}
            for tr, te in sp:
                if len(te) == 0 or y[tr].min() == y[tr].max() or y[te].min() == y[te].max():
                    continue
                pr = {"GENE_ADD": fit_predict(P[tr], y[tr], P[te], 1.0)}
                for m, X in (("GENE_FEAT", X_gene), ("PAIR_FEAT", X_pair), ("PAIR_FEAT_NET", X_net)):
                    clf = hgb(args.seed).fit(X[tr], y[tr])
                    pr[m] = clf.predict_proba(X[te])[:, 1]
                for m, v in pr.items():
                    fold_auc[m].append((roc_auc_score(y[te], v), len(te)))
                    n_test[m][0] += int(y[te].sum())
                    n_test[m][1] += int((1 - y[te]).sum())
            for m, vals in fold_auc.items():
                if not vals:
                    continue
                a_, w_ = np.array(vals).T
                rows.append((name, name.rsplit("_", 1)[1], kind, m, n_test[m][0], n_test[m][1],
                             float(np.sum(a_ * w_) / np.sum(w_))))
            print("%-22s %-6s %s" % (name, kind, "  ".join(
                "%s %.3f" % (r[3], r[6]) for r in rows if r[0] == name and r[2] == kind)), flush=True)
    out = pd.DataFrame(rows, columns=["stratum", "study", "split", "model", "n_pos_test", "n_neg_test", "auroc"])
    out.to_csv(args.out, sep="\t", index=False, float_format="%.6f")
    s = out.groupby(["split", "model", "study"]).auroc.mean().groupby(["split", "model"]).agg(["mean", "count"])
    print(s.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
