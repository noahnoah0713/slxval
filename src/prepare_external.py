#!/usr/bin/env python
"""Prepare an external CRISPR screen for SL_benchmark independent testing.

Typical run::

    python prepare_external.py \
        --repo-data   /path/to/SL_benchmark/data \
        --train-pairs synlethdb_pairs.csv \
        --external    slkb_export.csv \
        --cell-line   a549 \
        --xtimes      1 \
        --out-dir     out

It does four things, in order, and stops at the first one that fails:

1. builds the symbol -> node-id map and verifies it against the training labels
2. maps both label sets into id space, reporting what could not be mapped
3. audits how much of the external screen is already in training
4. writes the ``(pos_samples, neg_samples)`` pickle the harness loads

Run it inside the ``SLBench`` conda environment so the pickled scipy sparse
matrices match the versions the models unpickle with.
"""

from __future__ import absolute_import, division, print_function

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from slxval import audit as audit_mod
from slxval import external as ext
from slxval import idmap


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-data", required=True,
                   help="data/ directory of a SL_benchmark checkout")
    p.add_argument("--meta-table", default=None,
                   help="explicit path to fin_meta_table.csv")
    p.add_argument("--train-pairs", required=True,
                   help="in-house SL labels (symbol or id columns)")
    p.add_argument("--train-id-columns", action="store_true",
                   help="training table already holds unified ids, not symbols")
    p.add_argument("--train-neg", default=None,
                   help="curated non-SL training pairs; random pairs are "
                        "sampled when omitted")
    p.add_argument("--seed", type=int, default=123,
                   help="seed for negative sampling (upstream uses 123)")
    p.add_argument("--valid-frac", type=float, default=0.1,
                   help="fraction of in-house labels held out for model "
                        "selection; validation never uses the external screen")
    p.add_argument("--external", required=True,
                   help="external screen export")
    p.add_argument("--gene-a", default=None)
    p.add_argument("--gene-b", default=None)
    p.add_argument("--label-col", default=None)
    p.add_argument("--score-col", default=None)
    p.add_argument("--score-threshold", type=float, default=None,
                   help="used when the screen has no explicit label column")
    p.add_argument("--score-direction", choices=["less", "greater"],
                   default="less",
                   help="'less' = scores below the threshold are SL")
    p.add_argument("--cell-line", default=None,
                   help="suffix used in the harness filename")
    p.add_argument("--xtimes", type=int, default=1,
                   help="negative:positive ratio tag (1, 5, 20, 50)")
    p.add_argument("--negative-strategy", default="Random",
                   choices=["Random", "Exp"])
    p.add_argument("--kfold", type=int, default=5)
    p.add_argument("--filter-level", default="exact",
                   choices=["none", "exact", "semi", "cold"],
                   help="drop evaluation pairs contaminated at this level")
    p.add_argument("--id-space", default="union", choices=["union", "train"],
                   help="'union' extends the node space to cover external "
                        "genes; 'train' drops pairs outside the training space")
    p.add_argument("--out-dir", default="out")
    p.add_argument("--dry-run", action="store_true",
                   help="audit and report, write nothing")
    return p.parse_args(argv)


def load_training_pairs(path, id_map, use_ids):
    records, cols = ext.read_pair_table(path)
    raw = [(r["gene_a"], r["gene_b"]) for r in records]
    if use_ids:
        pairs, bad = [], []
        for a, b in raw:
            try:
                ia, ib = int(a), int(b)
            except (TypeError, ValueError):
                bad.append((a, b, "non_integer_id"))
                continue
            if ia == ib:
                bad.append((a, b, "self_pair"))
                continue
            pairs.append((ia, ib) if ia < ib else (ib, ia))
        return pairs, bad, cols
    pairs, bad = idmap.map_pairs(raw, id_map)
    return pairs, bad, cols


def main(argv=None):
    args = parse_args(argv)

    id_map, num_node_hint, source = idmap.load_id_map(args.repo_data,
                                                      args.meta_table)
    print("id map: %d symbols from %s" % (len(id_map), os.path.basename(source)))

    train_pairs, train_bad, train_cols = load_training_pairs(
        args.train_pairs, id_map, args.train_id_columns)
    print("training: %d pairs mapped, %d dropped (columns %s)"
          % (len(train_pairs), len(train_bad), train_cols["gene_a"] + "/" + train_cols["gene_b"]))
    if not train_pairs:
        print("ERROR: no training pairs could be mapped", file=sys.stderr)
        return 2

    label_ids = set()
    for a, b in train_pairs:
        label_ids.add(a)
        label_ids.add(b)
    train_num_node = max(label_ids) + 1
    check = idmap.verify_id_space(id_map, train_pairs, train_num_node)
    print("id space: %d distinct label ids, train num_node=%d, "
          "symbol coverage %.1f%%"
          % (check["n_label_ids"], train_num_node, 100 * check["coverage"]))
    for problem in check["problems"]:
        print("  WARNING: %s" % problem)

    records, ext_cols = ext.read_pair_table(
        args.external, gene_a=args.gene_a, gene_b=args.gene_b,
        label=args.label_col, score=args.score_col)
    print("external: %d rows (columns %s)" % (len(records), ext_cols))

    pos_sym, neg_sym, skipped = ext.split_labels(
        records, args.score_threshold, args.score_direction)
    print("external labels: %d positive, %d negative, %d skipped"
          % (len(pos_sym), len(neg_sym), len(skipped)))
    if not pos_sym:
        print("ERROR: no positive external pairs; check --label-col or "
              "--score-threshold", file=sys.stderr)
        return 2

    eval_pos, pos_bad = idmap.map_pairs(pos_sym, id_map)
    eval_neg, neg_bad = idmap.map_pairs(neg_sym, id_map)
    print("external mapped: %d positive (%d dropped), %d negative (%d dropped)"
          % (len(eval_pos), len(pos_bad), len(eval_neg), len(neg_bad)))

    print()
    result = audit_mod.audit(train_pairs, eval_pos)
    print(audit_mod.format_report(result,
                                  "contamination audit - positive pairs"))
    print()

    if args.filter_level != "none":
        before = len(eval_pos)
        eval_pos = audit_mod.filter_eval(eval_pos, train_pairs,
                                         args.filter_level)
        print("filter '%s': %d -> %d positive pairs"
              % (args.filter_level, before, len(eval_pos)))
        if eval_neg:
            eval_neg = audit_mod.filter_eval(eval_neg, train_pairs,
                                             args.filter_level)

    num_node, eval_pos, dropped_pos, space = ext.resolve_id_space(
        train_pairs, eval_pos, args.id_space)
    _, eval_neg, dropped_neg, _ = ext.resolve_id_space(
        train_pairs, eval_neg, args.id_space)
    print()
    print("node space '%s': num_node=%d (training alone would be %d)"
          % (space["mode"], num_node, space["train_num_node"]))
    print("  %d of %d external genes lie outside the training gene set"
          % (space["n_eval_genes_outside_train"], space["n_eval_genes"]))
    if args.id_space == "train":
        print("  dropped %d positive and %d negative pairs that the models "
              "cannot index" % (len(dropped_pos), len(dropped_neg)))
    else:
        print("  NOTE: every auxiliary feature matrix (KG, GO, PPI) must "
              "cover ids up to %d, or the models will fail to build" % (num_node - 1))

    if not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir)

    summary = {
        "id_map_source": source,
        "n_id_map": len(id_map),
        "num_node": num_node,
        "id_space_check": {k: v for k, v in check.items() if k != "problems"},
        "id_space_problems": check["problems"],
        "n_train_pairs": len(train_pairs),
        "n_external_rows": len(records),
        "external_columns": ext_cols,
        "n_eval_pos": len(eval_pos),
        "n_eval_neg": len(eval_neg),
        "filter_level": args.filter_level,
        "id_space": space,
        "audit": {
            "n_eval_pairs": result["n_eval_pairs"],
            "gene_overlap_frac": result["gene_overlap_frac"],
            "strata": {
                k: {"n": v["n"], "frac": v["frac"]}
                for k, v in result["strata"].items()
            },
        },
    }
    summary_path = os.path.join(args.out_dir, "audit_summary.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print("audit summary -> %s" % summary_path)

    if args.dry_run:
        print("dry run: no pickle written")
        return 0

    if not eval_neg:
        print("ERROR: no negative external pairs; the harness needs both "
              "classes", file=sys.stderr)
        return 2

    if args.train_neg:
        train_neg, train_neg_bad = load_training_pairs(
            args.train_neg, id_map, args.train_id_columns)[:2]
        print("training negatives: %d pairs from %s (%d dropped)"
              % (len(train_neg), os.path.basename(args.train_neg),
                 len(train_neg_bad)))
    else:
        train_neg = ext.sample_negatives(
            train_pairs, num_node,
            n_negatives=int(len(train_pairs) * args.xtimes),
            seed=args.seed, exclude=eval_pos)
        print("training negatives: %d randomly sampled (seed %d, ratio 1:%d); "
              "supply --train-neg to use curated non-SL pairs instead"
              % (len(train_neg), args.seed, args.xtimes))

    tr_pos, va_pos = ext.split_train_valid(train_pairs, args.valid_frac,
                                           args.seed)
    tr_neg, va_neg = ext.split_train_valid(train_neg, args.valid_frac,
                                           args.seed)
    print("in-house split: %d train / %d validation positive pairs "
          "(validation never touches the external screen)"
          % (len(tr_pos), len(va_pos)))

    pos_samples, neg_samples = ext.build_indep_pickle(
        train_pos=tr_pos,
        train_neg=tr_neg,
        eval_pos=eval_pos,
        eval_neg=eval_neg,
        num_node=num_node,
        kfold=args.kfold,
        valid_pos=va_pos,
        valid_neg=va_neg,
    )
    name = ext.expected_pickle_name(args.xtimes, args.cell_line,
                                    args.negative_strategy)
    out_path = os.path.join(args.out_dir, name)
    ext.write_indep_pickle(out_path, pos_samples, neg_samples)
    print("independent test set -> %s" % out_path)
    print()
    print("copy it to SL_benchmark/data/data_split/ and run, from src/:")
    print("  python main.py --indep_test --cell_line %s"
          % (args.cell_line or "<name>"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
