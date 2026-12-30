#!/usr/bin/env python
"""Evaluate one leave-one-study-out fold on its held-out study.

Two views of the held-out strata are scored with study_meta.py:
  syn   pairs matched on SynLethDB training degree (the main analysis),
        baseline DEG;
  slkb  pairs matched on the degree of the fold's SLKB training positives,
        baseline SLKBPROP, the summed number of SL calls of the two genes in
        the training studies.
SLKBPROP is written to the output folder for the run and removed afterwards.
"""

import argparse
import glob
import os
import shutil
import sys

import numpy as np

import study_meta


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fold-dir", required=True)
    p.add_argument("--syn-train", required=True)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--out-dir", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    t = np.load(os.path.join(args.fold_dir, "train.npz"))
    n = int(t["num_node"][0])
    calls = np.zeros(n)
    for a, b in np.asarray(t["train_pos"]).reshape(-1, 2):
        calls[a] += 1
        calls[b] += 1
    prop = os.path.join(args.out_dir, "prop.npy")
    np.save(prop, (calls[:, None] + calls[None, :]).astype(np.float32))
    syn = os.path.join(args.out_dir, "syn_eval")
    os.makedirs(syn, exist_ok=True)
    targets = {"train.npz": os.path.abspath(args.syn_train)}
    for f in glob.glob(os.path.join(args.fold_dir, "*.npz")):
        if os.path.basename(f) != "train.npz":
            targets[os.path.basename(f)] = os.path.abspath(f)
    for name, src in targets.items():
        dst = os.path.join(syn, name)
        if not os.path.exists(dst):
            os.symlink(src, dst)
    scores = list(args.scores) + ["SLKBPROP=" + prop]
    boot = ["--boot", str(args.boot)]
    try:
        study_meta.main(["--eval-dir", syn, "--scores"] + scores + boot
                        + ["--out-study", os.path.join(args.out_dir, "syn_study.tsv"),
                           "--out-meta", os.path.join(args.out_dir, "syn_meta.tsv")])
        study_meta.main(["--eval-dir", args.fold_dir, "--scores"] + scores + boot
                        + ["--baseline", "SLKBPROP",
                           "--out-study", os.path.join(args.out_dir, "slkb_study.tsv"),
                           "--out-meta", os.path.join(args.out_dir, "slkb_meta.tsv")])
    finally:
        os.remove(prop)
        shutil.rmtree(syn)
    return 0


if __name__ == "__main__":
    sys.exit(main())
