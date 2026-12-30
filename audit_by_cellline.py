#!/usr/bin/env python
"""Per-cell-line contamination audit and context-dependency ceiling for SLKB."""

from __future__ import absolute_import, division, print_function

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from slxval import audit as audit_mod
from slxval import idmap


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta-table", required=True)
    p.add_argument("--train-labels", required=True)
    p.add_argument("--slkb-scores", required=True)
    p.add_argument("--out-dir", default="out")
    p.add_argument("--min-cell-lines", type=int, default=2)
    return p.parse_args(argv)


def load_slkb(path):
    by_cell = defaultdict(set)
    labels = defaultdict(dict)
    with open(path) as fh:
        for row in csv.DictReader(fh):
            a = row["gene_1"].strip()
            b = row["gene_2"].strip()
            cell = row["cell_line_origin"].strip()
            study = row["study_origin"].strip()
            is_sl = row["SL_or_not"].strip().upper() == "SL"
            key = (a, b) if a <= b else (b, a)
            labels[key][(cell, study)] = is_sl
            if is_sl:
                by_cell[cell].add((a, b))
    return by_cell, labels


def context_ceiling(labels, min_cell_lines):
    tested = {k: v for k, v in labels.items() if len({c for c, _ in v}) >= min_cell_lines}
    consistent = 0
    sl_anywhere = 0
    sl_everywhere = 0
    for calls in tested.values():
        by_cell = defaultdict(list)
        for (cell, _), is_sl in calls.items():
            by_cell[cell].append(is_sl)
        per_cell = {c: any(v) for c, v in by_cell.items()}
        vals = set(per_cell.values())
        if len(vals) == 1:
            consistent += 1
        if True in vals:
            sl_anywhere += 1
            if False not in vals:
                sl_everywhere += 1
    n = len(tested)
    return {
        "pairs_tested_in_multiple_cell_lines": n,
        "label_consistent_across_cell_lines": consistent,
        "label_consistent_frac": round(consistent / n, 4) if n else 0.0,
        "sl_in_at_least_one": sl_anywhere,
        "sl_in_all_tested": sl_everywhere,
        "sl_reproducible_frac": round(sl_everywhere / sl_anywhere, 4) if sl_anywhere else 0.0,
    }


def main(argv=None):
    args = parse_args(argv)

    id_map, _, _ = idmap.load_id_map(os.path.dirname(args.meta_table), args.meta_table)
    train = [
        (int(r["unified_id_A"]), int(r["unified_id_B"]))
        for r in csv.DictReader(open(args.train_labels))
    ]

    by_cell, labels = load_slkb(args.slkb_scores)

    rows = []
    for cell in sorted(by_cell, key=lambda c: -len(by_cell[c])):
        pairs = sorted(by_cell[cell])
        genes = set()
        for a, b in pairs:
            genes.add(idmap.normalise_symbol(a))
            genes.add(idmap.normalise_symbol(b))
        mapped, _ = idmap.map_pairs(pairs, id_map)
        res = audit_mod.audit(train, mapped)
        st = res["strata"]
        rows.append({
            "cell_line": cell,
            "sl_pairs": len(pairs),
            "genes": len(genes),
            "genes_in_model_space": sum(1 for g in genes if g in id_map),
            "pairs_mapped": res["n_eval_pairs"],
            "pairs_lost_frac": round(1 - res["n_eval_pairs"] / len(pairs), 4) if pairs else 0.0,
            "exact_leak": st["exact_pair_leak"]["n"],
            "leak_frac": round(st["exact_pair_leak"]["frac"], 4),
            "clean_cv1": st["warm_cv1"]["n"],
            "cv2": st["semi_cold_cv2"]["n"],
            "cv3": st["cold_cv3"]["n"],
        })

    ceiling = context_ceiling(labels, args.min_cell_lines)

    if not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir)

    json.dump({"per_cell_line": rows, "context_ceiling": ceiling},
              open(os.path.join(args.out_dir, "audit_by_cellline.json"), "w"), indent=2)

    fields = ["cell_line", "sl_pairs", "genes", "genes_in_model_space", "pairs_mapped",
              "pairs_lost_frac", "exact_leak", "leak_frac", "clean_cv1", "cv2", "cv3"]
    with open(os.path.join(args.out_dir, "audit_by_cellline.tsv"), "w") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    hdr = "%-12s %7s %6s %7s %7s %7s %7s %7s" % (
        "cell_line", "SL", "genes", "mapped", "lost%", "leak", "leak%", "clean")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print("%-12s %7d %6d %7d %6.1f%% %7d %6.1f%% %7d" % (
            r["cell_line"], r["sl_pairs"], r["genes"], r["pairs_mapped"],
            100 * r["pairs_lost_frac"], r["exact_leak"],
            100 * r["leak_frac"], r["clean_cv1"]))
    print()
    print("CONTEXT DEPENDENCY (pairs tested in >= %d cell lines)" % args.min_cell_lines)
    for k, v in ceiling.items():
        print("  %-38s %s" % (k, v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
