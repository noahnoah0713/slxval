#!/usr/bin/env python
"""Leave-one-study-out training sets built from SLKB labels.

For each held-out study, training pairs come from every other SLKB study: a
pair is positive if any cell line of those studies called it SL and negative
if it was tested and never called SL. Pairs tested by the held-out study are
removed from training, negatives are subsampled 1:1, and 10% of each class is
kept for validation. The held-out study's evaluation strata are copied
unchanged. A gene-propensity score matrix (number of SL calls of each gene in
the training studies, summed over the two genes) is written for each fold.
"""

import argparse
import collections
import glob
import json
import os
import shutil
import sys

import numpy as np


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--valid-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--no-propensity", action="store_true")
    return p.parse_args(argv)


def pairs(a):
    return set(map(tuple, np.asarray(a).reshape(-1, 2).tolist()))


def as_array(s):
    return np.asarray(sorted(s), dtype=np.int64).reshape(-1, 2)


def main(argv=None):
    args = parse_args(argv)
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    n = int(t["num_node"][0])
    strata = {}
    for f in sorted(glob.glob(os.path.join(args.eval_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if name == "train":
            continue
        e = np.load(f)
        pos = pairs(e["eval_pos"]) | pairs(e["eval_pos_leaked"])
        neg = pairs(e["eval_neg"]) | pairs(e["eval_neg_conflict"])
        strata[name] = (name.rsplit("_", 1)[1], pos, neg - pos, len(pairs(e["eval_pos"])))
    targets = sorted({s for s, _, _, k in strata.values() if k >= args.min_pos})
    report = []
    for held in targets:
        sl, tested = set(), set()
        held_pairs = set()
        for name, (study, pos, neg, _) in strata.items():
            if study == held:
                held_pairs |= pos | neg
            else:
                sl |= pos
                tested |= pos | neg
        pos = (sl - held_pairs)
        neg = (tested - sl - held_pairs)
        rng = np.random.RandomState(args.seed)
        pos_l = sorted(pos)
        neg_l = sorted(neg)
        neg_pick = [neg_l[i] for i in rng.choice(len(neg_l), min(len(pos_l), len(neg_l)), replace=False)]
        def split(items):
            items = list(items)
            order = rng.permutation(len(items))
            k = int(round(len(items) * args.valid_frac))
            return [items[i] for i in order[k:]], [items[i] for i in order[:k]]
        tr_p, va_p = split(pos_l)
        tr_n, va_n = split(neg_pick)
        d = os.path.join(args.out_dir, "loso_" + held)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, "train.npz"), train_pos=as_array(tr_p),
                            train_neg=as_array(tr_n), valid_pos=as_array(va_p),
                            valid_neg=as_array(va_n), num_node=np.asarray([n]))
        for name, (study, _, _, _) in strata.items():
            if study == held:
                shutil.copy(os.path.join(args.eval_dir, name + ".npz"), d)
        if not args.no_propensity:
            calls = np.zeros(n)
            for a, b in sl - held_pairs:
                calls[a] += 1
                calls[b] += 1
            prop = (calls[:, None] + calls[None, :]).astype(np.float32)
            np.save(os.path.join(d, "scores_propensity.npy"), prop)
        rec = {"held_out": held, "train_pos": len(tr_p), "train_neg": len(tr_n),
               "valid_pos": len(va_p), "valid_neg": len(va_n),
               "train_genes": int(len(np.unique(as_array(tr_p + tr_n)))),
               "held_out_pairs_removed": len(held_pairs & tested)}
        report.append(rec)
        print(json.dumps(rec), flush=True)
    with open(os.path.join(args.out_dir, "loso_manifest.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
