#!/usr/bin/env python
"""Contamination audit per study x cell line, with screen design descriptors.

Aggregating by cell line alone merges screens of incompatible design: A549
appears in four studies, RPE1 in two. Each stratum here is one study in one
cell line, which is the unit at which grid coverage and leak rate are both
well defined.
"""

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
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meta-table", required=True)
    p.add_argument("--train-labels", required=True)
    p.add_argument("--slkb-scores", required=True)
    p.add_argument("--entities", default=None,
                   help="fin_entities.csv; supplies the older HGNC vocabulary "
                        "for the same unified ids")
    p.add_argument("--hgnc", default=None,
                   help="hgnc_complete_set.txt; resolves official renames")
    p.add_argument("--out-dir", default="out")
    p.add_argument("--min-cell-lines", type=int, default=2)
    return p.parse_args(argv)


def canon(a, b):
    a, b = a.strip(), b.strip()
    return (a, b) if a <= b else (b, a)


def load_slkb(path):
    tested = defaultdict(set)
    sl = defaultdict(set)
    genes = defaultdict(set)
    labels = defaultdict(dict)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            study = r["study_origin"].strip()
            cell = r["cell_line_origin"].strip()
            a, b = r["gene_1"].strip(), r["gene_2"].strip()
            pair = canon(a, b)
            key = (study, cell)
            tested[key].add(pair)
            genes[key].add(a)
            genes[key].add(b)
            is_sl = r["SL_or_not"].strip().upper() == "SL"
            labels[pair][(cell, study)] = is_sl
            if is_sl:
                sl[key].add(pair)
    return tested, sl, genes, labels


def context_ceiling(labels, min_cell_lines):
    tested = {k: v for k, v in labels.items()
              if len({c for c, _ in v}) >= min_cell_lines}
    consistent = sl_anywhere = sl_everywhere = 0
    for calls in tested.values():
        per_cell = defaultdict(bool)
        for (cell, _), is_sl in calls.items():
            per_cell[cell] = per_cell[cell] or is_sl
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
        "sl_reproducible_frac": (round(sl_everywhere / sl_anywhere, 4)
                                 if sl_anywhere else 0.0),
    }


def main(argv=None):
    args = parse_args(argv)

    id_map, _, _ = idmap.load_id_map(os.path.dirname(args.meta_table),
                                     args.meta_table)
    if args.entities or args.hgnc:
        id_map, vocab_report = idmap.extend_vocabulary(
            id_map, entities=args.entities, hgnc=args.hgnc,
            meta_table=args.meta_table)
        print("vocabulary: %d base + %d from entities + %d from HGNC "
              "prev_symbol = %d"
              % (vocab_report["base"], vocab_report["from_entities"],
                 vocab_report["from_hgnc"], vocab_report["total"]))
    else:
        vocab_report = {"base": len(id_map), "total": len(id_map)}
    train = [(int(r["unified_id_A"]), int(r["unified_id_B"]))
             for r in csv.DictReader(open(args.train_labels))]

    tested, sl, genes, labels = load_slkb(args.slkb_scores)

    rows = []
    for key in sorted(tested, key=lambda k: -len(sl[k])):
        study, cell = key
        sl_pairs = sorted(sl[key])
        n_tested = len(tested[key])
        n_genes = len(genes[key])
        full_grid = n_genes * (n_genes - 1) // 2
        norm_genes = set(idmap.normalise_symbol(g) for g in genes[key])

        row = {
            "study": study,
            "cell_line": cell,
            "genes_tested": n_genes,
            "pairs_tested": n_tested,
            "full_grid": full_grid,
            "grid_coverage": round(n_tested / full_grid, 6) if full_grid else 0.0,
            "genes_in_model_space": sum(1 for g in norm_genes if g in id_map),
            "genes_in_model_space_frac": (round(
                sum(1 for g in norm_genes if g in id_map) / len(norm_genes), 4)
                if norm_genes else 0.0),
            "sl_pairs": len(sl_pairs),
            "sl_rate": round(len(sl_pairs) / n_tested, 6) if n_tested else 0.0,
        }

        if sl_pairs:
            mapped, _ = idmap.map_pairs(sl_pairs, id_map)
            res = audit_mod.audit(train, mapped)
            st = res["strata"]
            row.update({
                "sl_mapped": res["n_eval_pairs"],
                "sl_lost_frac": round(1 - res["n_eval_pairs"] / len(sl_pairs), 4),
                "exact_leak": st["exact_pair_leak"]["n"],
                "leak_frac": round(st["exact_pair_leak"]["frac"], 4),
                "clean_cv1": st["warm_cv1"]["n"],
                "cv2": st["semi_cold_cv2"]["n"],
                "cv3": st["cold_cv3"]["n"],
            })
        else:
            row.update({"sl_mapped": 0, "sl_lost_frac": 0.0, "exact_leak": 0,
                        "leak_frac": 0.0, "clean_cv1": 0, "cv2": 0, "cv3": 0})
        rows.append(row)

    ceiling = context_ceiling(labels, args.min_cell_lines)

    if not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir)

    fields = ["study", "cell_line", "genes_tested", "pairs_tested", "full_grid",
              "grid_coverage", "genes_in_model_space", "genes_in_model_space_frac",
              "sl_pairs", "sl_rate", "sl_mapped", "sl_lost_frac", "exact_leak",
              "leak_frac", "clean_cv1", "cv2", "cv3"]
    tsv = os.path.join(args.out_dir, "audit_by_stratum.tsv")
    with open(tsv, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    json.dump({"vocabulary": vocab_report,
               "per_stratum": rows, "context_ceiling": ceiling},
              open(os.path.join(args.out_dir, "audit_by_stratum.json"), "w"),
              indent=2)

    hdr = ("%-10s %-11s %6s %8s %8s %7s %6s %7s %7s %7s"
           % ("study", "cell", "genes", "tested", "grid%", "SL", "SL%",
              "leak", "leak%", "clean"))
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print("%-10s %-11s %6d %8d %7.2f%% %7d %5.1f%% %7d %6.1f%% %7d"
              % (r["study"], r["cell_line"], r["genes_tested"],
                 r["pairs_tested"], 100 * r["grid_coverage"], r["sl_pairs"],
                 100 * r["sl_rate"], r["exact_leak"], 100 * r["leak_frac"],
                 r["clean_cv1"]))

    usable = [r for r in rows if r["sl_pairs"] >= 20]
    print()
    print("strata with >= 20 SL calls: %d of %d" % (len(usable), len(rows)))
    print("total clean CV1 pairs available: %d"
          % sum(r["clean_cv1"] for r in rows))
    print()
    print("CONTEXT DEPENDENCY (pairs tested in >= %d cell lines)"
          % args.min_cell_lines)
    for k, v in ceiling.items():
        print("  %-38s %s" % (k, v))
    print()
    print(tsv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
