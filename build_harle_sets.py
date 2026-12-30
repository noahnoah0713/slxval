#!/usr/bin/env python
"""External evaluation sets from the Harle et al. 2025 paralog screens.

Harle et al., Genome Biology 26:284 (2025), Additional file 1, Table S5: binary
hit calls of 472 gene pairs in 27 cancer cell lines.  Each cell line becomes a
stratum named <line>_harle2025 with hits as positives and the other screened
pairs as negatives.

Two evaluation directories are written:
  eval_harle         every pair
  eval_harle_noslkb  pairs that were never tested in any SLKB study
SynLethDB training positives go to eval_pos_leaked / eval_neg_conflict, and
training or validation negatives of the shared training set are dropped.
"""

import argparse
import csv
import json
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slxval import idmap

NUM_NODE = 9845
STUDY = "harle2025"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", required=True, help="Additional file 1 (xlsx)")
    p.add_argument("--meta-table", required=True)
    p.add_argument("--entities", default=None)
    p.add_argument("--hgnc", default=None)
    p.add_argument("--train-labels", required=True)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--slkb-scores", required=True)
    p.add_argument("--out-root", required=True)
    return p.parse_args(argv)


def as_array(pairs):
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)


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
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    used_neg = set(map(tuple, np.asarray(t["train_neg"]).reshape(-1, 2).tolist())) | \
        set(map(tuple, np.asarray(t["valid_neg"]).reshape(-1, 2).tolist()))
    slkb = pd.read_csv(args.slkb_scores, usecols=["gene_1", "gene_2"], dtype=str)
    slkb_pairs, _ = idmap.map_pairs(list(zip(slkb.gene_1, slkb.gene_2)), model_map)
    slkb_pairs = set(slkb_pairs)

    s5 = pd.read_excel(args.table, sheet_name="Table S5", header=3)
    lines = [c for c in s5.columns[1:] if not re.search("__", str(c))]
    mapped = {}
    for gp in s5["sorted_gene_pair"]:
        a, b = gp.split("|")
        m, _ = idmap.map_pairs([(a, b)], model_map)
        mapped[gp] = m[0] if m else None
    manifest = {"eval_harle": [], "eval_harle_noslkb": []}
    for sub in manifest:
        out = os.path.join(args.out_root, sub)
        os.makedirs(out, exist_ok=True)
        shutil.copyfile(os.path.join(args.eval_dir, "train.npz"), os.path.join(out, "train.npz"))
        for line in lines:
            pos, neg = set(), set()
            for gp, call in zip(s5["sorted_gene_pair"], s5[line]):
                p = mapped[gp]
                if p is None or pd.isna(call) or p in used_neg:
                    continue
                if sub.endswith("noslkb") and p in slkb_pairs:
                    continue
                (pos if int(call) == 1 else neg).add(p)
            neg -= pos
            name = "%s_%s" % (re.sub("[^A-Za-z0-9]", "", str(line)).lower(), STUDY)
            np.savez_compressed(os.path.join(out, name + ".npz"),
                                eval_pos=as_array(pos - train_pos), eval_neg=as_array(neg - train_pos),
                                eval_neg_conflict=as_array(neg & train_pos),
                                eval_pos_leaked=as_array(pos & train_pos))
            manifest[sub].append({"name": name, "cell_line": str(line),
                                  "eval_pos": len(pos - train_pos), "eval_neg": len(neg - train_pos),
                                  "exact_leak": len(pos & train_pos),
                                  "label_conflicts": len(neg & train_pos)})
        with open(os.path.join(out, "manifest.json"), "w") as fh:
            json.dump(manifest[sub], fh, indent=2)
    n_map = sum(v is not None for v in mapped.values())
    for sub, recs in manifest.items():
        print(sub, "pairs mapped %d/%d" % (n_map, len(mapped)),
              "lines %d" % len(recs), "pos %d" % sum(r["eval_pos"] for r in recs),
              "neg %d" % sum(r["eval_neg"] for r in recs),
              "leaked %d" % sum(r["exact_leak"] for r in recs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
