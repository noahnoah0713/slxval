#!/usr/bin/env python
"""Assemble one shared training set and per-stratum external evaluation sets.

Every model is trained once on SynLethDB.  Training negatives are sampled
away from every pair any SLKB screen tested, so a single trained model can be
scored against every stratum without any stratum's pairs having touched
training.  All output is plain integer arrays in .npz files.
"""

from __future__ import absolute_import, division, print_function

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from slxval import external as ext
from slxval import idmap

NUM_NODE = 9845


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meta-table", required=True)
    p.add_argument("--entities", default=None)
    p.add_argument("--hgnc", default=None)
    p.add_argument("--train-labels", required=True)
    p.add_argument("--slkb-scores", required=True)
    p.add_argument("--valid-frac", type=float, default=0.1)
    p.add_argument("--train-neg-ratio", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out-dir", default="out/eval")
    return p.parse_args(argv)


def canon(a, b):
    a, b = a.strip(), b.strip()
    return (a, b) if a <= b else (b, a)


def as_array(pairs):
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def main(argv=None):
    args = parse_args(argv)

    id_map, _, _ = idmap.load_id_map(os.path.dirname(args.meta_table),
                                     args.meta_table)
    if args.entities or args.hgnc:
        id_map, vocab = idmap.extend_vocabulary(
            id_map, entities=args.entities, hgnc=args.hgnc,
            meta_table=args.meta_table)
    model_map = {k: v for k, v in id_map.items() if v < NUM_NODE}

    train_pairs = sorted({(min(int(r["unified_id_A"]), int(r["unified_id_B"])),
                           max(int(r["unified_id_A"]), int(r["unified_id_B"])))
                          for r in csv.DictReader(open(args.train_labels))
                          if r["unified_id_A"] != r["unified_id_B"]})
    train_set = set(train_pairs)

    pos_sym, neg_sym = defaultdict(set), defaultdict(set)
    with open(args.slkb_scores) as fh:
        for r in csv.DictReader(fh):
            key = (r["study_origin"].strip(), r["cell_line_origin"].strip())
            pair = canon(r["gene_1"], r["gene_2"])
            if r["SL_or_not"].strip().upper() == "SL":
                pos_sym[key].add(pair)
            else:
                neg_sym[key].add(pair)

    strata = {}
    every_tested = set()
    for key in sorted(set(pos_sym) | set(neg_sym)):
        pos, _ = idmap.map_pairs(sorted(pos_sym.get(key, ())), model_map)
        neg, _ = idmap.map_pairs(sorted(neg_sym.get(key, ())), model_map)
        pos, neg = set(pos), set(neg)
        neg -= pos
        strata[key] = (pos, neg)
        every_tested |= pos | neg

    tr_pos, va_pos = ext.split_train_valid(train_pairs, args.valid_frac,
                                           args.seed)
    train_neg = ext.sample_negatives(
        train_pairs, NUM_NODE,
        n_negatives=int(len(train_pairs) * args.train_neg_ratio),
        seed=args.seed, exclude=every_tested)
    tr_neg, va_neg = ext.split_train_valid(train_neg, args.valid_frac,
                                           args.seed)
    tr_pos, va_pos, tr_neg, va_neg = [
        [(int(a), int(b)) for a, b in part]
        for part in (tr_pos, va_pos, tr_neg, va_neg)]
    assert not (set(tr_neg) | set(va_neg)) & every_tested

    if not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir)
    np.savez_compressed(
        os.path.join(args.out_dir, "train.npz"),
        train_pos=as_array(tr_pos), train_neg=as_array(tr_neg),
        valid_pos=as_array(va_pos), valid_neg=as_array(va_neg),
        num_node=np.asarray([NUM_NODE]))
    print("training   %d positive / %d negative" % (len(tr_pos), len(tr_neg)))
    print("validation %d positive / %d negative" % (len(va_pos), len(va_neg)))
    print("SLKB pairs excluded from negative sampling: %d" % len(every_tested))
    print()

    manifest = []
    hdr = "%-26s %6s %7s %6s %7s %6s %6s" % (
        "stratum", "pos", "neg", "leak", "confl", "tested", "repro%")
    print(hdr)
    for (study, cell), (pos, neg) in sorted(strata.items(),
                                            key=lambda kv: -len(kv[1][0])):
        name = "%s_%s" % (cell.lower().replace("-", ""), study)
        leaked = pos & train_set
        conflict = neg & train_set
        pos_clean = pos - train_set
        neg_clean = neg - train_set
        tested = len(leaked) + len(conflict)
        np.savez_compressed(
            os.path.join(args.out_dir, name + ".npz"),
            eval_pos=as_array(pos_clean), eval_neg=as_array(neg_clean),
            eval_neg_conflict=as_array(conflict),
            eval_pos_leaked=as_array(leaked))
        rec = {
            "name": name, "study": study, "cell_line": cell,
            "eval_pos": len(pos_clean), "eval_neg": len(neg_clean),
            "exact_leak": len(leaked), "label_conflicts": len(conflict),
            "synlethdb_pairs_tested": tested,
            "synlethdb_reproduced_frac": (round(len(leaked) / float(tested), 4)
                                          if tested else None),
        }
        manifest.append(rec)
        print("%-26s %6d %7d %6d %7d %6d %6s" % (
            name, len(pos_clean), len(neg_clean), len(leaked), len(conflict),
            tested, "%.1f" % (100.0 * len(leaked) / tested) if tested else "-"))

    with open(os.path.join(args.out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
