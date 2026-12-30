#!/usr/bin/env python
"""A small interpretable model on pair-level biological features.

Features: DepMap co-expression and co-essentiality (signed and absolute), PPI
adjacency and the number of shared PPI neighbours. A gradient-boosted tree
model is trained on an evaluation folder's training split (normally the one
with degree-matched negatives, so gene popularity cannot be used) and scores
every gene pair; the full matrix is written for the usual analyses.
"""

import argparse
import os
import sys

import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--coexp", required=True)
    p.add_argument("--coess", required=True)
    p.add_argument("--ppi", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--chunk", type=int, default=200)
    return p.parse_args(argv)


def load_ppi(path, n):
    m = sparse.load_npz(path).tocsr()
    m = ((m + m.T) > 0).astype(np.float32)
    m.setdiag(0)
    m.eliminate_zeros()
    return m[:n, :n].tocsr()


class Features(object):
    names = ["coexp", "abs_coexp", "coess", "abs_coess", "ppi_edge", "ppi_shared"]

    def __init__(self, coexp, coess, ppi):
        self.coexp, self.coess, self.ppi = coexp, coess, ppi

    def pairs(self, a, b):
        x = np.empty((len(a), 6), dtype=np.float32)
        ce = np.asarray(self.coexp[a, b], dtype=np.float32)
        cs = np.asarray(self.coess[a, b], dtype=np.float32)
        x[:, 0], x[:, 1], x[:, 2], x[:, 3] = ce, np.abs(ce), cs, np.abs(cs)
        x[:, 4] = np.asarray(self.ppi[a, b]).ravel()
        x[:, 5] = np.asarray(self.ppi[a].multiply(self.ppi[b]).sum(axis=1)).ravel()
        return x

    def rows(self, r0, r1, n):
        k = r1 - r0
        x = np.empty((k * n, 6), dtype=np.float32)
        ce = np.asarray(self.coexp[r0:r1], dtype=np.float32)
        cs = np.asarray(self.coess[r0:r1], dtype=np.float32)
        x[:, 0], x[:, 1] = ce.ravel(), np.abs(ce).ravel()
        x[:, 2], x[:, 3] = cs.ravel(), np.abs(cs).ravel()
        block = self.ppi[r0:r1]
        x[:, 4] = block.toarray().ravel()
        x[:, 5] = (block @ self.ppi).toarray().ravel()
        return x


def main(argv=None):
    args = parse_args(argv)
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    n = int(t["num_node"][0])
    F = Features(np.load(args.coexp, mmap_mode="r"), np.load(args.coess, mmap_mode="r"),
                 load_ppi(args.ppi, n))

    def xy(pk, nk):
        p = np.asarray(t[pk]).reshape(-1, 2)
        q = np.asarray(t[nk]).reshape(-1, 2)
        pairs = np.vstack([p, q])
        return F.pairs(pairs[:, 0], pairs[:, 1]), np.r_[np.ones(len(p)), np.zeros(len(q))]

    Xtr, ytr = xy("train_pos", "train_neg")
    Xva, yva = xy("valid_pos", "valid_neg")
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                         early_stopping=True, random_state=args.seed)
    clf.fit(Xtr, ytr)
    print("validation AUROC %.4f" % roc_auc_score(yva, clf.predict_proba(Xva)[:, 1]))
    for i, name in enumerate(Features.names):
        print("  single-feature validation AUROC %-11s %.4f" % (name, roc_auc_score(yva, Xva[:, i])))
    out = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.float32, shape=(n, n))
    for r0 in range(0, n, args.chunk):
        r1 = min(n, r0 + args.chunk)
        out[r0:r1] = clf.predict_proba(F.rows(r0, r1, n))[:, 1].reshape(r1 - r0, n)
    np.fill_diagonal(out, 0)
    out.flush()
    print("score matrix written to %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
