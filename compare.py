#!/usr/bin/env python
"""Compare reproduced tables with the reference tables.

For every reference table the matching reproduced table is joined on its text
columns. The report gives the largest absolute difference of each estimate
column and how often the two runs agree on whether a confidence interval
excludes its null value (0.5 for AUROC, 0 for differences).
"""

import argparse
import glob
import hashlib
import os
import sys

import numpy as np
import pandas as pd

KEY_HINTS = ["study", "stratum", "cell_line", "model", "analysis", "variant",
             "quantity", "method", "set", "name"]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--only", default="")
    p.add_argument("--skip", default="")
    p.add_argument("--report", default="comparison.tsv")
    return p.parse_args(argv)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def null_for(m, base):
    if base.startswith("diff"):
        return pd.Series(0.0, index=m.index)
    if base == "" and "quantity" in m.columns:
        return m["quantity"].map(lambda q: 0.5 if q == "auroc" else 0.0)
    return pd.Series(0.5, index=m.index)


def interval_pairs(cols):
    pairs = []
    for c in cols:
        if c.endswith("lo") and (c[:-2] + "hi") in cols:
            pairs.append((c[:-2].rstrip("_"), c, c[:-2] + "hi"))
    return pairs


def compare_table(ref_path, new_path):
    ref = pd.read_csv(ref_path, sep="\t")
    new = pd.read_csv(new_path, sep="\t")
    common = [c for c in ref.columns if c in new.columns]
    keys = [c for c in common if c in KEY_HINTS or not pd.api.types.is_numeric_dtype(ref[c])]
    if not keys:
        return {"rows_ref": len(ref), "rows_matched": 0, "note": "no key columns"}
    m = ref.merge(new, on=keys, suffixes=("_ref", "_new"))
    rec = {"rows_ref": len(ref), "rows_new": len(new), "rows_matched": len(m)}
    est = [c for c in common if c not in keys and pd.api.types.is_numeric_dtype(ref[c])
           and not c.endswith("lo") and not c.endswith("hi") and not c.startswith("n_")
           and not c.startswith("eff_") and not c.startswith("p_") and c not in
           ("se", "diff_se", "tau2", "i2", "k_studies", "n_strata", "n_genes",
            "n_studies_lo_gt", "n_studies_hi_lt", "n_scored", "n_orig_sl", "boot")]
    worst, worst_col, meds = 0.0, "", []
    for c in est:
        d = (m[c + "_ref"] - m[c + "_new"]).abs().dropna()
        if len(d) and d.max() >= worst:
            worst, worst_col = float(d.max()), c
        meds.extend(d.tolist())
    if est:
        rec["max_abs_diff"] = worst
        rec["max_abs_diff_column"] = worst_col
        rec["median_abs_diff"] = float(np.median(meds)) if meds else float("nan")
    agree, total = 0, 0
    for base, lo, hi in interval_pairs(common):
        nv = null_for(m, base)
        a = (m[lo + "_ref"] > nv) | (m[hi + "_ref"] < nv)
        b = (m[lo + "_new"] > nv) | (m[hi + "_new"] < nv)
        agree += int((a == b).sum())
        total += len(m)
    if total:
        rec["ci_decisions_agree"] = "%d/%d" % (agree, total)
    return rec


def compare_npz(ref_path, new_path):
    a, b = np.load(ref_path), np.load(new_path)
    if sorted(a.files) != sorted(b.files):
        return "differs"
    same = all(a[k].shape == b[k].shape and (a[k] == b[k]).all() for k in a.files)
    return "identical" if same else "differs"


def main(argv=None):
    args = parse_args(argv)
    rows = []
    for ref in sorted(glob.glob(os.path.join(args.reference, "**", "*"), recursive=True)):
        if not os.path.isfile(ref):
            continue
        rel = os.path.relpath(ref, args.reference)
        only = [x for x in args.only.split(",") if x]
        skip = [x for x in args.skip.split(",") if x]
        if only and not any(rel.startswith(x) for x in only):
            continue
        if any(rel.startswith(x) for x in skip):
            continue
        new = os.path.join(args.out, rel)
        rec = {"file": rel}
        if not os.path.exists(new):
            rec["status"] = "missing"
        elif ref.endswith(".tsv"):
            try:
                rec.update(compare_table(ref, new))
                rec["status"] = "identical" if digest(ref) == digest(new) else "compared"
            except Exception as exc:
                rec["status"] = "error: %s" % exc
        elif ref.endswith(".npz"):
            rec["status"] = compare_npz(ref, new)
        else:
            rec["status"] = "identical" if digest(ref) == digest(new) else "differs"
        rows.append(rec)
        print("%-58s %s" % (rel, " ".join("%s=%s" % (k, ("%.4g" % v) if isinstance(v, float) else v)
                                           for k, v in rec.items() if k != "file")), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.out, args.report), sep="\t", index=False)
    print("\n%d reference files: %s" % (len(out), out["status"].value_counts().to_dict()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
