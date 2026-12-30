#!/usr/bin/env python
"""Share of evaluation pairs that are edges of the benchmark PPI and KG graphs.

For every stratum with at least --min-pos clean positives the fraction of
positive and negative pairs that are PPI edges (benchmark matrix, symmetrised)
and gene-gene KG edges is reported, with the AUROC of the PPI edge indicator.
The same fractions are given for the SynLethDB training and validation splits.
"""

import argparse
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
    p.add_argument("--ppi", required=True)
    p.add_argument("--kg", required=True)
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    n = int(t["num_node"][0])
    ppi = sparse.load_npz(args.ppi).tocsr()
    ppi = ((ppi + ppi.T) > 0).tocsr()
    kg = pd.read_csv(args.kg)
    a, b = kg["unified_id_A"].values, kg["unified_id_B"].values
    keep = (a < n) & (b < n) & (a != b)
    kgm = sparse.csr_matrix((np.ones(keep.sum(), bool), (a[keep], b[keep])), shape=(n, n))
    kgm = ((kgm + kgm.T) > 0).tocsr()

    def rate(m, p):
        return float(np.asarray(m[p[:, 0], p[:, 1]]).ravel().mean()) if len(p) else np.nan

    rows = []
    for split in ["train", "valid"]:
        p = np.asarray(t[split + "_pos"]).reshape(-1, 2)
        q = np.asarray(t[split + "_neg"]).reshape(-1, 2)
        rows.append(("synlethdb_" + split, "synlethdb", len(p), len(q), rate(ppi, p), rate(ppi, q),
                     np.nan, rate(kgm, p), rate(kgm, q)))
    for f in sorted(glob.glob(os.path.join(args.eval_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if name == "train":
            continue
        e = np.load(f)
        p = np.asarray(e["eval_pos"]).reshape(-1, 2)
        q = np.asarray(e["eval_neg"]).reshape(-1, 2)
        if len(p) < args.min_pos or len(q) == 0:
            continue
        pairs = np.vstack([p, q])
        y = np.r_[np.ones(len(p)), np.zeros(len(q))]
        edge = np.asarray(ppi[pairs[:, 0], pairs[:, 1]]).ravel().astype(float)
        rows.append((name, name.rsplit("_", 1)[1], len(p), len(q), rate(ppi, p), rate(ppi, q),
                     roc_auc_score(y, edge), rate(kgm, p), rate(kgm, q)))
    out = pd.DataFrame(rows, columns=["set", "study", "n_pos", "n_neg", "ppi_edge_pos", "ppi_edge_neg",
                                      "ppi_edge_auroc", "kg_edge_pos", "kg_edge_neg"])
    out.to_csv(args.out, sep="\t", index=False)
    print(out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
