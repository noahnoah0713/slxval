"""Label-definition sensitivity for SLKB.

SLKB ships both the original authors' SL calls and nine standardised
re-analyses of the same raw screen data. This measures how far those
definitions agree, stratified by study and cell line, so that between-study
differences in call rate and score scale cannot confound the comparison.
"""

from __future__ import absolute_import, division, print_function

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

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

SHORT = {
    "gemini_score_SL_score_Strong": "gemini_strong",
    "gemini_score_SL_score_SensitiveLethality": "gemini_sens_leth",
    "gemini_score_SL_score_SensitiveRecovery": "gemini_sens_rec",
    "horlbeck_score_SL_score": "horlbeck",
    "mageck_score_SL_score": "mageck",
    "mageck_score_Z_SL_score": "mageck_z",
    "median_b_score_SL_score": "median_b",
    "median_b_score_Z_SL_score": "median_b_z",
    "median_nb_score_SL_score": "median_nb",
    "median_nb_score_Z_SL_score": "median_nb_z",
    "sgrna_derived_b_score_SL_score": "sgrna_b",
    "sgrna_derived_nb_score_SL_score": "sgrna_nb",
}

MIN_POS = 10
MIN_NEG = 10


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--original", required=True)
    p.add_argument("--calculated", required=True)
    p.add_argument("--out-dir", default="out")
    p.add_argument("--min-pos", type=int, default=MIN_POS)
    return p.parse_args(argv)


def canon(a, b):
    a, b = a.strip(), b.strip()
    return (a, b) if a <= b else (b, a)


def auroc(scored):
    scored = sorted(scored, key=lambda t: t[0])
    n = len(scored)
    npos = sum(1 for _, y in scored if y)
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return None, npos, nneg
    i = 0
    rsum = 0.0
    while i < n:
        j = i
        while j + 1 < n and scored[j + 1][0] == scored[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for t in range(i, j + 1):
            if scored[t][1]:
                rsum += avg
        i = j + 1
    return (rsum - npos * (npos + 1) / 2.0) / (npos * nneg), npos, nneg


def jaccard(a, b):
    if not a and not b:
        return None
    u = len(a | b)
    return len(a & b) / float(u) if u else None


def load_original(path):
    calls = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            key = (canon(r["gene_1"], r["gene_2"]),
                   r["study_origin"].strip(),
                   r["cell_line_origin"].strip())
            calls[key] = r["SL_or_not"].strip().upper() == "SL"
    return calls


def load_calculated(path, calls):
    strata = defaultdict(lambda: defaultdict(list))
    unmatched = 0
    with open(path) as fh:
        for r in csv.DictReader(fh):
            pair = canon(r["gene_1"], r["gene_2"])
            study = r["study_origin"].strip()
            cell = r["cell_line_origin"].strip()
            key = (pair, study, cell)
            if key not in calls:
                unmatched += 1
                continue
            y = calls[key]
            for m in METHODS:
                v = r[m].strip()
                if not v or v == "NA":
                    continue
                try:
                    x = float(v)
                except ValueError:
                    continue
                strata[(study, cell)][m].append((x, pair, y))
    return strata, unmatched


def global_direction(strata):
    acc = defaultdict(list)
    for key, bym in strata.items():
        for m, rows in bym.items():
            a, npos, nneg = auroc([(x, y) for x, _, y in rows])
            if a is None or npos < MIN_POS or nneg < MIN_NEG:
                continue
            acc[m].append((a, npos + nneg))
    direction = {}
    detail = {}
    for m, vals in acc.items():
        lower = sum(w for a, w in vals if a < 0.5)
        higher = sum(w for a, w in vals if a > 0.5)
        direction[m] = "lower" if lower >= higher else "higher"
        detail[m] = {
            "n_strata": len(vals),
            "weight_lower_is_lethal": lower,
            "weight_higher_is_lethal": higher,
            "consistent": (lower == 0 or higher == 0),
        }
    return direction, detail


def main(argv=None):
    args = parse_args(argv)
    calls = load_original(args.original)
    print("original calls: %d pairs" % len(calls))

    strata, unmatched = load_calculated(args.calculated, calls)
    print("strata: %d study x cell_line, %d calculated rows unmatched"
          % (len(strata), unmatched))

    direction, dirdetail = global_direction(strata)
    print()
    print("=== lethal direction per method (vote weighted by stratum size) ===")
    print("%-18s %-8s %7s %10s %10s %s"
          % ("method", "lethal", "strata", "w_lower", "w_higher", "consistent"))
    for m in METHODS:
        if m not in direction:
            continue
        d = dirdetail[m]
        print("%-18s %-8s %7d %10d %10d %s"
              % (SHORT[m], direction[m], d["n_strata"],
                 d["weight_lower_is_lethal"], d["weight_higher_is_lethal"],
                 "yes" if d["consistent"] else "NO"))

    rows = []
    for (study, cell), bym in sorted(strata.items()):
        for m in METHODS:
            if m not in bym or m not in direction:
                continue
            data = bym[m]
            sign = 1.0 if direction[m] == "higher" else -1.0
            a, npos, nneg = auroc([(sign * x, y) for x, _, y in data])
            if a is None or npos < args.min_pos or nneg < MIN_NEG:
                continue
            ranked = sorted(data, key=lambda t: sign * t[0], reverse=True)
            topn = set(p for _, p, _ in ranked[:npos])
            orig = set(p for _, p, y in data if y)
            rows.append({
                "study": study,
                "cell_line": cell,
                "method": SHORT[m],
                "n_scored": npos + nneg,
                "n_orig_sl": npos,
                "orig_sl_rate": npos / float(npos + nneg),
                "auroc": a,
                "jaccard_rank_matched": jaccard(topn, orig),
                "recall_rank_matched": len(topn & orig) / float(len(orig)),
            })

    pairwise = []
    for (study, cell), bym in sorted(strata.items()):
        avail = [m for m in METHODS if m in bym and m in direction]
        sets = {}
        n_orig = None
        for m in avail:
            data = bym[m]
            npos = sum(1 for _, _, y in data if y)
            if npos < args.min_pos or len(data) - npos < MIN_NEG:
                continue
            n_orig = npos
            sign = 1.0 if direction[m] == "higher" else -1.0
            ranked = sorted(data, key=lambda t: sign * t[0], reverse=True)
            sets[m] = set(p for _, p, _ in ranked[:npos])
        keys = sorted(sets)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                pairwise.append({
                    "study": study,
                    "cell_line": cell,
                    "method_a": SHORT[keys[i]],
                    "method_b": SHORT[keys[j]],
                    "n_sl": n_orig,
                    "jaccard": jaccard(sets[keys[i]], sets[keys[j]]),
                })

    if not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir)

    tsv = os.path.join(args.out_dir, "label_sensitivity.tsv")
    with open(tsv, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    ptsv = os.path.join(args.out_dir, "label_sensitivity_pairwise.tsv")
    with open(ptsv, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pairwise[0].keys()), delimiter="\t")
        w.writeheader()
        for r in pairwise:
            w.writerow(r)

    strata_rows = []
    bym_s = defaultdict(list)
    for r in rows:
        bym_s[(r["study"], r["cell_line"])].append(r)
    pw_s = defaultdict(list)
    for p in pairwise:
        if p["jaccard"] is not None:
            pw_s[(p["study"], p["cell_line"])].append(p["jaccard"])
    for key in sorted(bym_s):
        rs = bym_s[key]
        n = rs[0]["n_scored"]
        npos = rs[0]["n_orig_sl"]
        inter = npos * npos / float(n)
        union = 2.0 * npos - inter
        expected = inter / union if union > 0 else None
        obs = sorted(pw_s.get(key, []))
        med_obs = obs[len(obs) // 2] if obs else None
        au = sorted(r["auroc"] for r in rs)
        strata_rows.append({
            "study": key[0],
            "cell_line": key[1],
            "n_scored": n,
            "n_orig_sl": npos,
            "orig_sl_rate": round(npos / float(n), 6),
            "n_methods": len(rs),
            "median_auroc_vs_original": round(au[len(au) // 2], 4),
            "n_pairwise": len(obs),
            "expected_jaccard": round(expected, 4) if expected else None,
            "median_observed_jaccard": round(med_obs, 4) if med_obs is not None else None,
            "obs_over_chance": (round(med_obs / expected, 3)
                                if med_obs is not None and expected else None),
        })
    stsv = os.path.join(args.out_dir, "label_sensitivity_strata.tsv")
    with open(stsv, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(strata_rows[0].keys()),
                           delimiter="\t")
        w.writeheader()
        for r in strata_rows:
            w.writerow(r)

    summary = {
        "n_original_calls": len(calls),
        "n_strata": len(strata),
        "n_unmatched_calculated_rows": unmatched,
        "direction": {SHORT[m]: direction[m] for m in direction},
        "direction_detail": {SHORT[m]: dirdetail[m] for m in dirdetail},
        "min_pos": args.min_pos,
    }
    with open(os.path.join(args.out_dir, "label_sensitivity.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print()
    print("=== agreement with original call, by method (median over strata) ===")
    bym = defaultdict(list)
    for r in rows:
        bym[r["method"]].append(r)
    print("%-18s %7s %9s %9s %9s %9s"
          % ("method", "strata", "med_auroc", "min", "max", "med_jacc"))
    for m in sorted(bym, key=lambda x: -sorted(r["auroc"] for r in bym[x])[len(bym[x]) // 2]):
        rs = bym[m]
        au = sorted(r["auroc"] for r in rs)
        ja = sorted(r["jaccard_rank_matched"] for r in rs)
        print("%-18s %7d %9.3f %9.3f %9.3f %9.3f"
              % (m, len(rs), au[len(au) // 2], au[0], au[-1], ja[len(ja) // 2]))

    print()
    print("=== pairwise agreement between re-analysis methods (rank-matched) ===")
    jv = sorted(p["jaccard"] for p in pairwise if p["jaccard"] is not None)
    if jv:
        print("comparisons %d   median Jaccard %.3f   IQR %.3f-%.3f   min %.3f max %.3f"
              % (len(jv), jv[len(jv) // 2], jv[len(jv) // 4],
                 jv[3 * len(jv) // 4], jv[0], jv[-1]))

    print()
    print("%s" % tsv)
    print("%s" % stsv)
    print("%s" % ptsv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
