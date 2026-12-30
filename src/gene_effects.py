#!/usr/bin/env python
"""Decompose SL labels into gene main effects and pair-specific interaction.

An additive gene-effect model, logit P(SL) = b0 + g_a + g_b with an L2 penalty,
is fitted on one-hot gene indicators. It can only express how SL-prone each
gene is, never which partner matters.

  synlethdb  fit on the training split of an evaluation folder and score its
             validation split; report the additive model's AUROC and, for each
             score matrix, the AUROC before and after matching validation pairs
             on the additive score (what is left is pair-specific).
  slkb       for every stratum, 5-fold cross-validated additive-model AUROC on
             all labelled pairs of that screen, reported for the clean
             evaluation pairs.

Confidence intervals come from a gene-level bootstrap.
"""

import argparse
import os
import sys

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gene_bootstrap import wauc
from replicate_ceiling import exact_or_quantile_weights


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["synlethdb", "slkb"], required=True)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--scores", nargs="*", default=[], help="name=path")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--boot", type=int, default=500)
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def design(pairs, genes):
    idx = {g: i for i, g in enumerate(genes)}
    rows = np.repeat(np.arange(len(pairs)), 2)
    cols = np.array([idx[g] for g in pairs.ravel()])
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(pairs), len(genes)))


def fit_predict(train_pairs, train_y, test_pairs, C):
    genes = np.unique(np.concatenate([train_pairs.ravel(), test_pairs.ravel()]))
    clf = LogisticRegression(C=C, max_iter=2000)
    clf.fit(design(train_pairs, genes), train_y)
    return clf.decision_function(design(test_pairs, genes))


def gene_boot(pairs, y, scores, weights, boot, seed):
    genes = np.unique(pairs.ravel())
    ix = np.searchsorted(genes, pairs)
    rng = np.random.RandomState(seed)
    out = {k: np.full(boot, np.nan) for k in scores}
    for b in range(boot):
        mult = np.bincount(rng.randint(0, len(genes), len(genes)), minlength=len(genes)).astype(float)
        mw = mult[ix[:, 0]] * mult[ix[:, 1]]
        for k, s in scores.items():
            out[k][b] = wauc(y, s, weights[k] * mw)
    return out


def pairs_of(e, keys):
    return np.concatenate([np.asarray(e[k]).reshape(-1, 2) for k in keys]) if keys else np.zeros((0, 2), int)


def run_synlethdb(args, mats, fh):
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    trp, trn = np.asarray(t["train_pos"]).reshape(-1, 2), np.asarray(t["train_neg"]).reshape(-1, 2)
    vap, van = np.asarray(t["valid_pos"]).reshape(-1, 2), np.asarray(t["valid_neg"]).reshape(-1, 2)
    tr = np.vstack([trp, trn])
    ty = np.r_[np.ones(len(trp)), np.zeros(len(trn))]
    va = np.vstack([vap, van])
    vy = np.r_[np.ones(len(vap)), np.zeros(len(van))]
    gscore = fit_predict(tr, ty, va, args.C)
    keep, wn = exact_or_quantile_weights(gscore[vy == 1], gscore[vy == 0], args.bins)
    wmatch = np.r_[keep.astype(float), wn]
    scores, weights, labels = {"GENE_EFFECT": gscore}, {"GENE_EFFECT": np.ones(len(vy))}, []
    for name, m in mats.items():
        s = np.asarray(m[va[:, 0], va[:, 1]], dtype=np.float64)
        scores[name] = s
        weights[name] = np.ones(len(vy))
        scores[name + "|gene_matched"] = s
        weights[name + "|gene_matched"] = wmatch
    draws = gene_boot(va, vy, scores, weights, args.boot, args.seed)
    fh.write("set\tpredictor\tanalysis\tn_pos\tn_neg\tauroc\tlo\thi\n")
    for k in scores:
        name, an = (k.split("|") + ["unmatched"])[:2]
        point = wauc(vy, scores[k], weights[k])
        d = draws[k][np.isfinite(draws[k])]
        fh.write("%s\t%s\t%s\t%d\t%d\t%.6f\t%.6f\t%.6f\n" % (
            os.path.basename(os.path.normpath(args.eval_dir)), name, an, len(vap), len(van),
            point, np.percentile(d, 2.5), np.percentile(d, 97.5)))
        print("%-14s %-15s %.3f [%.3f, %.3f]" % (name, an, point, np.percentile(d, 2.5),
                                                 np.percentile(d, 97.5)), flush=True)


def run_slkb(args, fh):
    import glob
    fh.write("stratum\tn_pos\tn_neg\tn_genes\tpairs_per_gene\tauroc_gene_cv\tlo\thi\n")
    for f in sorted(glob.glob(os.path.join(args.eval_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if name == "train":
            continue
        e = np.load(f)
        clean_p = pairs_of(e, ["eval_pos"])
        clean_n = pairs_of(e, ["eval_neg"])
        if len(clean_p) < args.min_pos or len(clean_n) < 2:
            continue
        allp = np.vstack([clean_p, pairs_of(e, ["eval_pos_leaked"])])
        alln = np.vstack([clean_n, pairs_of(e, ["eval_neg_conflict"])])
        X = np.vstack([allp, alln])
        y = np.r_[np.ones(len(allp)), np.zeros(len(alln))]
        is_clean = np.r_[np.ones(len(clean_p), bool), np.zeros(len(allp) - len(clean_p), bool),
                         np.ones(len(clean_n), bool), np.zeros(len(alln) - len(clean_n), bool)]
        pred = np.full(len(y), np.nan)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        for tr, te in skf.split(X, y):
            pred[te] = fit_predict(X[tr], y[tr], X[te], args.C)
        Xc, yc, pc = X[is_clean], y[is_clean], pred[is_clean]
        d = gene_boot(Xc, yc, {"g": pc}, {"g": np.ones(len(yc))}, args.boot, args.seed)["g"]
        d = d[np.isfinite(d)]
        genes = np.unique(X.ravel())
        a = roc_auc_score(yc, pc)
        fh.write("%s\t%d\t%d\t%d\t%.2f\t%.6f\t%.6f\t%.6f\n" % (
            name, int(yc.sum()), int((1 - yc).sum()), len(genes), 2.0 * len(X) / len(genes), a,
            np.percentile(d, 2.5), np.percentile(d, 97.5)))
        print("%-22s pos %5d neg %6d genes %5d pairs/gene %6.1f  gene-effect AUROC %.3f [%.3f, %.3f]" % (
            name, yc.sum(), (1 - yc).sum(), len(genes), 2.0 * len(X) / len(genes), a,
            np.percentile(d, 2.5), np.percentile(d, 97.5)), flush=True)


def main(argv=None):
    args = parse_args(argv)
    mats = {}
    for item in args.scores:
        name, path = item.split("=", 1)
        mats[name] = np.load(path, mmap_mode="r")
    with open(args.out, "w") as fh:
        if args.mode == "synlethdb":
            run_synlethdb(args, mats, fh)
        else:
            run_slkb(args, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
