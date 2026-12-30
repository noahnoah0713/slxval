import argparse
import collections
import csv
import glob
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

METHODS = [
    "gemini_score_SL_score_Strong",
    "gemini_score_SL_score_SensitiveLethality",
    "gemini_score_SL_score_SensitiveRecovery",
    "horlbeck_score_SL_score",
    "mageck_score_SL_score",
    "mageck_score_Z_SL_score",
    "median_b_score_SL_score",
    "median_b_score_Z_SL_score",
    "median_nb_score_SL_score",
    "median_nb_score_Z_SL_score",
    "sgrna_derived_b_score_SL_score",
    "sgrna_derived_nb_score_SL_score",
]
SHORT = {m: m.replace("_score_SL_score", "").replace("_SL_score", "")
         .replace("gemini_score_", "gemini_").replace("sgrna_derived_", "sgrna_")
         for m in METHODS}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--original", required=True)
    p.add_argument("--calculated", required=True)
    p.add_argument("--meta-table", required=True)
    p.add_argument("--entities", required=True)
    p.add_argument("--hgnc", default=None)
    p.add_argument("--out-dir", required=True)
    return p.parse_args(argv)


def canon(a, b):
    a, b = a.strip(), b.strip()
    return (a, b) if a <= b else (b, a)


def pairs(a):
    return set(map(tuple, np.asarray(a).reshape(-1, 2).tolist()))


def as_array(s):
    return np.asarray(sorted(s), dtype=np.int64).reshape(-1, 2)


def main(argv=None):
    args = parse_args(argv)
    from slxval import idmap
    id_map, _, _ = idmap.load_id_map(os.path.dirname(args.meta_table), args.meta_table)
    id_map, _ = idmap.extend_vocabulary(id_map, entities=args.entities, hgnc=args.hgnc,
                                        meta_table=args.meta_table)
    id_map = {k: v for k, v in id_map.items() if v < 9845}

    def to_id(pair):
        a, b = id_map.get(pair[0]), id_map.get(pair[1])
        if a is None or b is None or a == b:
            return None
        return (a, b) if a < b else (b, a)

    train = np.load(os.path.join(args.eval_dir, "train.npz"))
    syn = pairs(np.r_[train["train_pos"].reshape(-1, 2), train["valid_pos"].reshape(-1, 2)])

    universe = {}
    for f in glob.glob(os.path.join(args.eval_dir, "*.npz")):
        name = os.path.splitext(os.path.basename(f))[0]
        if name == "train":
            continue
        e = np.load(f)
        universe[name] = set().union(*[pairs(e[k]) for k in e.files])

    orig = {}
    with open(args.original) as fh:
        for r in csv.DictReader(fh):
            key = (r["study_origin"].strip(), r["cell_line_origin"].strip())
            orig.setdefault(key, {})[canon(r["gene_1"], r["gene_2"])] = (
                r["SL_or_not"].strip().upper() == "SL")

    calc = collections.defaultdict(dict)
    with open(args.calculated) as fh:
        for r in csv.DictReader(fh):
            key = (r["study_origin"].strip(), r["cell_line_origin"].strip())
            vals = {}
            for m in METHODS:
                v = r.get(m, "NA")
                vals[m] = float(v) if v not in ("NA", "", None) else np.nan
            calc[key][canon(r["gene_1"], r["gene_2"])] = vals

    orient = {}
    for m in METHODS:
        aucs = []
        for key, rows in calc.items():
            if key not in orig:
                continue
            y, s = [], []
            for pair, vals in rows.items():
                if pair in orig[key] and np.isfinite(vals[m]):
                    y.append(orig[key][pair])
                    s.append(vals[m])
            if 0 < sum(y) < len(y):
                aucs.append(roc_auc_score(y, s))
        orient[m] = 1.0 if np.median(aucs) >= 0.5 else -1.0
        print("%-42s strata %2d median AUROC vs original %.3f -> SL = %s score"
              % (m, len(aucs), np.median(aucs), "higher" if orient[m] > 0 else "lower"))

    os.makedirs(args.out_dir, exist_ok=True)
    report = []
    for m in METHODS:
        mdir = os.path.join(args.out_dir, SHORT[m])
        os.makedirs(mdir, exist_ok=True)
        np.savez_compressed(os.path.join(mdir, "train.npz"), **{k: train[k] for k in train.files})
        for (study, cell), rows in sorted(calc.items()):
            name = "%s_%s" % (cell.lower().replace("-", ""), study)
            if name not in universe or (study, cell) not in orig:
                continue
            scored = [(orient[m] * vals[m], pair) for pair, vals in rows.items()
                      if np.isfinite(vals[m]) and pair in orig[(study, cell)]]
            if not scored:
                continue
            k = sum(orig[(study, cell)][p] for _, p in scored)
            scored.sort(key=lambda t: (-t[0], t[1]))
            sl = {p for _, p in scored[:k]}
            pos, neg, n_sym, n_map = set(), set(), 0, 0
            for _, p in scored:
                n_sym += 1
                q = to_id(p)
                if q is None or q not in universe[name]:
                    continue
                n_map += 1
                (pos if p in sl else neg).add(q)
            neg -= pos
            np.savez_compressed(os.path.join(mdir, name + ".npz"),
                                eval_pos=as_array(pos - syn), eval_neg=as_array(neg - syn),
                                eval_neg_conflict=as_array(neg & syn),
                                eval_pos_leaked=as_array(pos & syn))
            report.append({"method": SHORT[m], "stratum": name, "scored_pairs": n_sym,
                           "mapped_in_universe": n_map, "universe": len(universe[name]),
                           "k": k, "eval_pos": len(pos - syn), "eval_neg": len(neg - syn)})
    with open(os.path.join(args.out_dir, "alt_label_manifest.json"), "w") as fh:
        json.dump({"orientation": {SHORT[m]: orient[m] for m in METHODS},
                   "strata": report}, fh, indent=1)
    cov = collections.defaultdict(lambda: [0, 0])
    for r in report:
        cov[r["method"]][0] += r["mapped_in_universe"]
        cov[r["method"]][1] += r["universe"]
    for m, (a, b) in cov.items():
        print("%-16s mapped %d of %d universe pairs (%.1f%%)" % (m, a, b, 100.0 * a / b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
