#!/usr/bin/env python
"""Temporal split of the SynLethDB training labels by publication year.

Every benchmark positive pair is dated by the earliest publication year among
the PubMed records SynLethDB cites for it.  Pairs dated at or before --cutoff
form the training positives, later pairs the test positives.  Pairs without
a PubMed record, or dated before --min-year (a known wrong PubMed id), are
left out of both.

Training and validation negatives are sampled at random away from every
SynLethDB positive.  Test negatives are sampled the same way, away from the
training negatives, --neg-ratio times the number of test positives.

The test positives are written as three strata of one evaluation directory:
  <tag>_all       every later pair
  <tag>_exp       later pairs with at least one later record that is not a
                  computational prediction or text mining
  <tag>_nonslkb   later pairs none of whose later records comes from an SLKB
                  study or from the GEMINI re-analysis of SLKB screens
"""

import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slxval import external as ext

NUM_NODE = 9845
SOFT = {"Computational Prediction", "Text Mining"}
SLKB_PMIDS = {"30033366", "34857952", "28319085", "33956155", "28319113", "33637726",
              "29452643", "34469736", "29251726", "26864203", "36060092", "31300006"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synlethdb", required=True, help="Human.SL.detailed.tsv")
    p.add_argument("--years", required=True, help="pmid_years.tsv")
    p.add_argument("--meta-table", required=True)
    p.add_argument("--train-labels", required=True)
    p.add_argument("--cutoff", type=int, default=2015)
    p.add_argument("--min-year", type=int, default=1990)
    p.add_argument("--valid-frac", type=float, default=0.1)
    p.add_argument("--neg-ratio", type=int, default=10)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out-dir", required=True)
    return p.parse_args(argv)


def as_array(pairs):
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def main(argv=None):
    args = parse_args(argv)
    tag = "ts%d" % args.cutoff
    e2u = {}
    with open(args.meta_table) as fh:
        for r in csv.DictReader(fh):
            if r["entrez_id"]:
                e2u[r["entrez_id"]] = int(r["unified_id"])
    years = {}
    with open(args.years) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["year"]:
                years[r["pmid"]] = int(r["year"])
    universe = {(min(int(r["unified_id_A"]), int(r["unified_id_B"])),
                 max(int(r["unified_id_A"]), int(r["unified_id_B"])))
                for r in csv.DictReader(open(args.train_labels))
                if r["unified_id_A"] != r["unified_id_B"]}
    records = collections.defaultdict(list)
    with open(args.synlethdb) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            a, b = e2u.get(r["x:START_ID"]), e2u.get(r["y:END_ID"])
            if a is None or b is None or a == b:
                continue
            p = (min(a, b), max(a, b))
            if p not in universe:
                continue
            y = years.get((r["pubmed_id"] or "").strip())
            if y is None or y < args.min_year:
                continue
            records[p].append((y, r["pubmed_id"].strip(),
                               set(s.strip() for s in r["rel_source"].replace("|", ";").split(";"))))
    first = {p: min(y for y, _, _ in recs) for p, recs in records.items()}
    train_pos = sorted(p for p, y in first.items() if y <= args.cutoff)
    test_pos = sorted(p for p, y in first.items() if y > args.cutoff)
    later = {p: [r for r in records[p] if r[0] > args.cutoff] for p in test_pos}
    exp_pos = [p for p in test_pos if any(src - SOFT for _, _, src in later[p])]
    nonslkb_pos = [p for p in test_pos if not any(pm in SLKB_PMIDS for _, pm, _ in later[p])]

    tr_pos, va_pos = ext.split_train_valid(train_pos, args.valid_frac, args.seed)
    neg = ext.sample_negatives(sorted(universe), NUM_NODE, n_negatives=len(train_pos),
                               seed=args.seed, exclude=set())
    tr_neg, va_neg = ext.split_train_valid(neg, args.valid_frac, args.seed)
    tr_pos, va_pos, tr_neg, va_neg = [[(int(a), int(b)) for a, b in part]
                                      for part in (tr_pos, va_pos, tr_neg, va_neg)]
    rng = np.random.RandomState(args.seed + 1)
    taken = set(universe) | set(tr_neg) | set(va_neg)
    want = args.neg_ratio * len(test_pos)
    test_neg = set()
    while len(test_neg) < want:
        a = rng.randint(0, NUM_NODE, size=2 * want)
        b = rng.randint(0, NUM_NODE, size=2 * want)
        for x, y in zip(a.tolist(), b.tolist()):
            if x == y:
                continue
            p = (min(x, y), max(x, y))
            if p not in taken and p not in test_neg:
                test_neg.add(p)
                if len(test_neg) == want:
                    break
    os.makedirs(args.out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(args.out_dir, "train.npz"),
                        train_pos=as_array(tr_pos), train_neg=as_array(tr_neg),
                        valid_pos=as_array(va_pos), valid_neg=as_array(va_neg),
                        num_node=np.asarray([NUM_NODE]))
    empty = as_array([])
    manifest = []
    for name, pos in (("all", test_pos), ("exp", exp_pos), ("nonslkb", nonslkb_pos)):
        stratum = "%s_%s" % (tag, name)
        np.savez_compressed(os.path.join(args.out_dir, stratum + ".npz"),
                            eval_pos=as_array(pos), eval_neg=as_array(test_neg),
                            eval_neg_conflict=empty, eval_pos_leaked=empty)
        top = collections.Counter(pm for p in pos for pm in {r[1] for r in later[p]})
        rec = {"name": stratum, "eval_pos": len(pos), "eval_neg": len(test_neg),
               "top_pmids": [[k, v] for k, v in top.most_common(5)]}
        manifest.append(rec)
    summary = {"cutoff": args.cutoff, "dated_pairs": len(first),
               "undated_or_excluded": len(universe) - len(first),
               "train_pos": len(tr_pos), "valid_pos": len(va_pos),
               "train_neg": len(tr_neg), "valid_neg": len(va_neg), "strata": manifest}
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
