#!/usr/bin/env python
"""Training sets that separate SynLethDB labels by where they come from.

Each benchmark positive pair is linked to its SynLethDB records (PubMed id and
evidence source).

--mode noslkb
    The shared training set with every positive removed that has at least one
    record from an SLKB study or from the GEMINI re-analysis of SLKB screens
    (PMID 31300006).  Negatives and all evaluation strata are copied unchanged,
    so the external evaluation stays pair-for-pair the same.

--mode source
    Positives supported only by computational prediction or text mining form
    the training set.  Positives supported only by other evidence form the
    test strata
      src_exp         every such pair
      src_expnonslkb  such pairs without any SLKB-derived record
    Negatives are sampled as in build_time_split.py.
"""

import argparse
import collections
import csv
import glob
import json
import os
import shutil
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
    p.add_argument("--mode", choices=["noslkb", "source"], required=True)
    p.add_argument("--synlethdb", required=True)
    p.add_argument("--meta-table", required=True)
    p.add_argument("--train-labels", required=True)
    p.add_argument("--eval-dir", default=None)
    p.add_argument("--valid-frac", type=float, default=0.1)
    p.add_argument("--neg-ratio", type=int, default=10)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out-dir", required=True)
    return p.parse_args(argv)


def as_array(pairs):
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def pair_records(args):
    e2u = {}
    with open(args.meta_table) as fh:
        for r in csv.DictReader(fh):
            if r["entrez_id"]:
                e2u[r["entrez_id"]] = int(r["unified_id"])
    universe = {(min(int(r["unified_id_A"]), int(r["unified_id_B"])),
                 max(int(r["unified_id_A"]), int(r["unified_id_B"])))
                for r in csv.DictReader(open(args.train_labels))
                if r["unified_id_A"] != r["unified_id_B"]}
    src = collections.defaultdict(set)
    pmids = collections.defaultdict(set)
    with open(args.synlethdb) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            a, b = e2u.get(r["x:START_ID"]), e2u.get(r["y:END_ID"])
            if a is None or b is None or a == b:
                continue
            p = (min(a, b), max(a, b))
            if p not in universe:
                continue
            src[p] |= set(s.strip() for s in r["rel_source"].replace("|", ";").split(";"))
            if (r["pubmed_id"] or "").strip():
                pmids[p].add(r["pubmed_id"].strip())
    return universe, src, pmids


def noslkb(args, universe, src, pmids):
    drop = {p for p in universe if pmids.get(p, set()) & SLKB_PMIDS}
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    os.makedirs(args.out_dir, exist_ok=True)
    keep = {}
    for k in ("train_pos", "valid_pos"):
        arr = np.asarray(t[k]).reshape(-1, 2)
        m = np.array([(min(a, b), max(a, b)) not in drop for a, b in arr.tolist()], bool)
        keep[k] = arr[m]
    np.savez_compressed(os.path.join(args.out_dir, "train.npz"), train_pos=keep["train_pos"],
                        train_neg=t["train_neg"], valid_pos=keep["valid_pos"],
                        valid_neg=t["valid_neg"], num_node=t["num_node"])
    for f in glob.glob(os.path.join(args.eval_dir, "*.npz")) + \
            glob.glob(os.path.join(args.eval_dir, "*.json")):
        if os.path.basename(f) != "train.npz":
            shutil.copyfile(f, os.path.join(args.out_dir, os.path.basename(f)))
    return {"mode": "noslkb", "removed_pairs": len(drop),
            "train_pos": int(len(keep["train_pos"])), "valid_pos": int(len(keep["valid_pos"])),
            "train_pos_before": int(len(np.asarray(t["train_pos"]).reshape(-1, 2))),
            "valid_pos_before": int(len(np.asarray(t["valid_pos"]).reshape(-1, 2)))}


def source(args, universe, src, pmids):
    soft = sorted(p for p in universe if src.get(p) and src[p] <= SOFT)
    hard = sorted(p for p in universe if src.get(p) and not (src[p] & SOFT))
    hard_nonslkb = [p for p in hard if not (pmids.get(p, set()) & SLKB_PMIDS)]
    tr_pos, va_pos = ext.split_train_valid(soft, args.valid_frac, args.seed)
    neg = ext.sample_negatives(sorted(universe), NUM_NODE, n_negatives=len(soft),
                               seed=args.seed, exclude=set())
    tr_neg, va_neg = ext.split_train_valid(neg, args.valid_frac, args.seed)
    tr_pos, va_pos, tr_neg, va_neg = [[(int(a), int(b)) for a, b in part]
                                      for part in (tr_pos, va_pos, tr_neg, va_neg)]
    rng = np.random.RandomState(args.seed + 1)
    taken = set(universe) | set(tr_neg) | set(va_neg)
    want = args.neg_ratio * len(hard)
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
    strata = []
    for name, pos in (("src_exp", hard), ("src_expnonslkb", hard_nonslkb)):
        np.savez_compressed(os.path.join(args.out_dir, name + ".npz"),
                            eval_pos=as_array(pos), eval_neg=as_array(test_neg),
                            eval_neg_conflict=empty, eval_pos_leaked=empty)
        strata.append({"name": name, "eval_pos": len(pos), "eval_neg": len(test_neg)})
    return {"mode": "source", "soft_only_pairs": len(soft), "experimental_only_pairs": len(hard),
            "mixed_or_unknown_pairs": len(universe) - len(soft) - len(hard),
            "train_pos": len(tr_pos), "valid_pos": len(va_pos), "train_neg": len(tr_neg),
            "valid_neg": len(va_neg), "strata": strata}


def main(argv=None):
    args = parse_args(argv)
    universe, src, pmids = pair_records(args)
    if args.mode == "noslkb":
        if not args.eval_dir:
            raise SystemExit("--eval-dir is required for --mode noslkb")
        summary = noslkb(args, universe, src, pmids)
    else:
        summary = source(args, universe, src, pmids)
    with open(os.path.join(args.out_dir, "source_manifest.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
