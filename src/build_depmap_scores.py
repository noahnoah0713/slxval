#!/usr/bin/env python
"""DepMap correlation matrices and pair scores from the benchmark CSV files.

The benchmark ships DepMap_Expression_corr.csv and DepMap_Effect_corr.csv:
gene-by-gene correlation tables whose row index and column header are
unified gene ids (the column order is not the row order). Values are placed by
id into a num_node x num_node float32 matrix (genes absent from the table stay
NaN) and saved as <name>_corr.npy. Pair scores are the correlation with NaN set
to 0 and a zero diagonal, plus their absolute value:
  scores_coexp.npy, scores_coexp_abs.npy  (expression)
  scores_coess.npy, scores_coess_abs.npy  (gene effect, co-essentiality)
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expression", required=True)
    p.add_argument("--effect", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--num-node", type=int, default=9845)
    p.add_argument("--chunk", type=int, default=500)
    p.add_argument("--keep-corr", action="store_true")
    return p.parse_args(argv)


def read_corr(path, n, out_path, chunk):
    cols = pd.read_csv(path, nrows=0).columns[1:].astype(int).values
    m = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n, n))
    m[:] = np.nan
    for block in pd.read_csv(path, index_col=0, chunksize=chunk, dtype=np.float32):
        rows = block.index.astype(int).values
        vals = block.values.astype(np.float32)
        sub = np.full((len(rows), n), np.nan, dtype=np.float32)
        sub[:, cols] = vals
        m[rows] = sub
    m.flush()
    return m


def write_scores(corr, out_dir, name, n, chunk):
    s = np.lib.format.open_memmap(os.path.join(out_dir, "scores_%s.npy" % name), mode="w+",
                                  dtype=np.float32, shape=(n, n))
    a = np.lib.format.open_memmap(os.path.join(out_dir, "scores_%s_abs.npy" % name), mode="w+",
                                  dtype=np.float32, shape=(n, n))
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        x = np.nan_to_num(np.asarray(corr[r0:r1]), nan=0.0)
        idx = np.arange(r0, r1)
        x[idx - r0, idx] = 0
        s[r0:r1] = x
        a[r0:r1] = np.abs(x)
    s.flush()
    a.flush()


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    n = args.num_node
    for src, corr_name, name in [(args.expression, "DepMap_Expression_corr.npy", "coexp"),
                                 (args.effect, "DepMap_Effect_corr.npy", "coess")]:
        corr_path = os.path.join(args.out_dir, corr_name)
        corr = read_corr(src, n, corr_path, args.chunk)
        write_scores(corr, args.out_dir, name, n, args.chunk)
        print("%s: %d NaN in correlation matrix, scores written" % (
            name, int(sum(np.isnan(corr[r0:r0 + 1000]).sum() for r0 in range(0, n, 1000)))), flush=True)
        del corr
        if not args.keep_corr:
            os.remove(corr_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
