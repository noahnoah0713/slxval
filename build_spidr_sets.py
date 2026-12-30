#!/usr/bin/env python
"""External evaluation sets from the SPIDR DNA damage response screen.

Fielden et al., Nature 2025 (PMID 40205037), Supplementary Table 3: GEMINI
sensitive scores of every tested gene pair in RPE-1 TP53-/- cells.  A pair is
SL when its score is at or below --cutoff, otherwise not SL.

Genes whose label carries the suffix "_mis" are kept out of the main set and
written to a second set in which the suffix is stripped.  Pairs that are
SynLethDB training positives are moved to eval_pos_leaked / eval_neg_conflict,
and pairs that are training or validation negatives of the shared training
set are dropped and counted.  Each set is written as its own evaluation
directory holding a copy of train.npz, so every analysis that takes
--eval-dir runs on it unchanged.
"""

import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slxval import idmap

NUM_NODE = 9845
STUDY = "40205037"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table3", required=True)
    p.add_argument("--meta-table", required=True)
    p.add_argument("--entities", default=None)
    p.add_argument("--hgnc", default=None)
    p.add_argument("--train-labels", required=True)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--cutoff", type=float, default=-1.0)
    p.add_argument("--neg-max", type=float, default=None)
    p.add_argument("--out-root", required=True)
    return p.parse_args(argv)


def as_array(pairs):
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def load_pairs(path):
    a = np.load(path)
    return {k: set(map(tuple, np.asarray(a[k]).reshape(-1, 2).tolist())) for k in a.files
            if k != "num_node"}


def main(argv=None):
    args = parse_args(argv)
    id_map, _, _ = idmap.load_id_map(os.path.dirname(args.meta_table), args.meta_table)
    if args.entities or args.hgnc:
        id_map, _ = idmap.extend_vocabulary(id_map, entities=args.entities, hgnc=args.hgnc,
                                            meta_table=args.meta_table)
    model_map = {k: v for k, v in id_map.items() if v < NUM_NODE}
    train_pos = {(min(int(r["unified_id_A"]), int(r["unified_id_B"])),
                  max(int(r["unified_id_A"]), int(r["unified_id_B"])))
                 for r in csv.DictReader(open(args.train_labels))
                 if r["unified_id_A"] != r["unified_id_B"]}
    tr = load_pairs(os.path.join(args.eval_dir, "train.npz"))
    used_neg = tr["train_neg"] | tr["valid_neg"]

    sets = {"main": ({}, {}), "mis": ({}, {})}
    n_rows = n_between = 0
    with open(args.table3) as fh:
        for r in csv.DictReader(fh):
            n_rows += 1
            g1, g2 = r["gene_combination"].split(";")
            score = float(r["sens.score"])
            mis = g1.endswith("_mis") or g2.endswith("_mis")
            g1, g2 = g1.replace("_mis", ""), g2.replace("_mis", "")
            if args.neg_max is not None and args.cutoff < score <= args.neg_max:
                n_between += 1
                continue
            label = score <= args.cutoff
            mapped, _ = idmap.map_pairs([(g1, g2)], model_map)
            if not mapped:
                continue
            p = mapped[0]
            for key in (("main", "mis") if not mis else ("mis",)):
                d = sets[key][0 if label else 1]
                d[p] = d.get(p, False) or label
    manifest = []
    for key, (pos_d, neg_d) in sets.items():
        pos = set(pos_d)
        neg = set(neg_d) - pos
        out = os.path.join(args.out_root, "eval_spidr" if key == "main" else "eval_spidr_mis")
        os.makedirs(out, exist_ok=True)
        shutil.copyfile(os.path.join(args.eval_dir, "train.npz"), os.path.join(out, "train.npz"))
        dropped = (pos | neg) & used_neg
        pos -= dropped
        neg -= dropped
        leaked, conflict = pos & train_pos, neg & train_pos
        pos_c, neg_c = pos - train_pos, neg - train_pos
        name = "rpe1_%s" % STUDY
        np.savez_compressed(os.path.join(out, name + ".npz"),
                            eval_pos=as_array(pos_c), eval_neg=as_array(neg_c),
                            eval_neg_conflict=as_array(conflict),
                            eval_pos_leaked=as_array(leaked))
        genes = np.unique(as_array(pos_c | neg_c).ravel())
        rec = {"set": key, "name": name, "study": STUDY, "cell_line": "RPE1",
               "cutoff": args.cutoff, "neg_max": args.neg_max,
               "eval_pos": len(pos_c), "eval_neg": len(neg_c), "genes": int(len(genes)),
               "exact_leak": len(leaked), "label_conflicts": len(conflict),
               "dropped_training_negatives": len(dropped)}
        with open(os.path.join(out, "manifest.json"), "w") as fh:
            json.dump([rec], fh, indent=2)
        manifest.append(rec)
        print(json.dumps(rec))
    print("rows %d, skipped between cutoff and neg-max %d" % (n_rows, n_between))
    return 0


if __name__ == "__main__":
    sys.exit(main())
