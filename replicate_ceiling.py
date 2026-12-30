#!/usr/bin/env python
"""Replicate ceiling: how well do other cell lines of the same screen predict a
cell line's SL calls, compared with the degree baseline and the models.

For every study screened in two or more cell lines, each line in turn is the
target. Its evaluation pairs are scored by the other lines of the same study:
REPLICATE is the mean within-line z-score of the oriented SL score, REPL_CALL
the fraction of other lines calling the pair SL, and SCREENDEG the summed
number of SL calls of the two genes in the other lines, leaving the pair
itself out (a gene-level propensity that uses no information about the pair).
When a propensity takes no more distinct values than there are bins, matching
uses one bin per value. Four weightings
are reported: unmatched, matched on SynLethDB training degree, matched on
SCREENDEG, and matched on a cross-validated additive gene-effect score fitted
within the target screen itself (gene_effects.py), which removes every
gene-level difference the target screen can reveal. Confidence intervals come from a gene-level bootstrap within each
study; studies are pooled with a DerSimonian-Laird random-effects model.
"""

import argparse
import collections
import csv
import glob
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gene_bootstrap import wauc
from matched_eval import weights as match_weights
from study_meta import random_effects

ANALYSES = ("unmatched", "syn_matched", "screen_matched", "gene_matched")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--original", required=True)
    p.add_argument("--meta-table", required=True)
    p.add_argument("--entities", required=True)
    p.add_argument("--hgnc", default=None)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--baseline", default="DEG")
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out-stratum", required=True)
    p.add_argument("--out-study", required=True)
    p.add_argument("--out-meta", required=True)
    return p.parse_args(argv)


def canon(a, b):
    a, b = a.strip(), b.strip()
    return (a, b) if a <= b else (b, a)


def load_screens(path, to_id):
    rows = collections.defaultdict(dict)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            q = to_id(canon(r["gene_1"], r["gene_2"]))
            if q is None:
                continue
            try:
                score = float(r["SL_score"])
            except ValueError:
                continue
            if not np.isfinite(score):
                continue
            key = (r["study_origin"].strip(), r["cell_line_origin"].strip())
            rows[key][q] = (score, r["SL_or_not"].strip().upper() == "SL")
    return rows


def exact_or_quantile_weights(dpos, dneg, n_bins):
    values = np.unique(dpos)
    discrete = np.allclose(dpos, np.round(dpos)) and np.allclose(dneg, np.round(dneg))
    if len(values) > n_bins or not discrete:
        return match_weights(dpos, dneg, n_bins)
    cp = {v: float((dpos == v).sum()) for v in values}
    cn = {v: float((dneg == v).sum()) for v in values}
    keep = np.array([cn[v] > 0 for v in dpos])
    total = sum(cp[v] for v in values if cn[v] > 0)
    wn = np.array([(cp[v] / total) / cn[v] if v in cp and cn[v] > 0 else 0.0 for v in dneg])
    wn *= keep.sum() / wn.sum() if wn.sum() > 0 else 0
    return keep, wn


def cv_gene_effect(e, target_pairs, seed, C=1.0):
    from gene_effects import fit_predict
    from sklearn.model_selection import StratifiedKFold
    keys = ("eval_pos", "eval_pos_leaked", "eval_neg", "eval_neg_conflict")
    parts = [np.asarray(e[k]).reshape(-1, 2) for k in keys]
    X = np.vstack(parts)
    y = np.r_[np.ones(len(parts[0]) + len(parts[1])), np.zeros(len(parts[2]) + len(parts[3]))]
    pred = np.full(len(y), np.nan)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        pred[te] = fit_predict(X[tr], y[tr], X[te], C)
    look = {tuple(p): v for p, v in zip(X.tolist(), pred)}
    return np.array([look[tuple(p)] for p in target_pairs.tolist()])


def oriented_z(screen):
    pairs = list(screen)
    s = np.array([screen[p][0] for p in pairs])
    y = np.array([screen[p][1] for p in pairs])
    sign = 1.0
    if 0 < y.sum() < len(y) and roc_auc_score(y, s) < 0.5:
        sign = -1.0
    z = sign * s
    sd = z.std()
    z = (z - z.mean()) / (sd if sd > 0 else 1.0)
    return dict(zip(pairs, z)), {p: c for p, c in zip(pairs, y)}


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

    screens = load_screens(args.original, to_id)
    train = np.load(os.path.join(args.eval_dir, "train.npz"))
    deg = np.bincount(np.asarray(train["train_pos"]).reshape(-1, 2).ravel(),
                      minlength=int(train["num_node"][0])).astype(float)
    mats = {}
    for item in args.scores:
        name, path = item.split("=", 1)
        mats[name] = np.load(path, mmap_mode="r")
    predictors = ["REPLICATE", "REPL_CALL", "SCREENDEG"] + list(mats)

    by_study = collections.defaultdict(list)
    for (study, cell) in screens:
        by_study[study].append(cell)
    oriented = {k: oriented_z(v) for k, v in screens.items()}

    strata_rows, study_rows = [], []
    for study in sorted(by_study):
        cells = sorted(by_study[study])
        if len(cells) < 2:
            continue
        targets = []
        for cell in cells:
            name = "%s_%s" % (cell.lower().replace("-", ""), study)
            path = os.path.join(args.eval_dir, name + ".npz")
            if not os.path.exists(path):
                continue
            e = np.load(path)
            pos = [tuple(p) for p in np.asarray(e["eval_pos"]).reshape(-1, 2).tolist()]
            neg = [tuple(p) for p in np.asarray(e["eval_neg"]).reshape(-1, 2).tolist()]
            others = [c for c in cells if c != cell]
            z = [oriented[(study, c)][0] for c in others]
            calls = [oriented[(study, c)][1] for c in others]
            sdeg = collections.Counter()
            for cl in calls:
                for (a, b), is_sl in cl.items():
                    if is_sl:
                        sdeg[a] += 1
                        sdeg[b] += 1

            def feats(p):
                zs = [d[p] for d in z if p in d]
                cs = [d[p] for d in calls if p in d]
                if not zs:
                    return None
                own = sum(cs)
                return (np.mean(zs), np.mean(cs), sdeg[p[0]] + sdeg[p[1]] - 2 * own)

            fp = [(p, feats(p)) for p in pos]
            fn = [(p, feats(p)) for p in neg]
            fp = [(p, f) for p, f in fp if f is not None]
            fn = [(p, f) for p, f in fn if f is not None]
            if len(fp) < args.min_pos or len(fn) < 2:
                continue
            pairs = np.array([p for p, _ in fp] + [p for p, _ in fn], dtype=np.int64)
            y = np.r_[np.ones(len(fp)), np.zeros(len(fn))]
            F = np.array([f for _, f in fp] + [f for _, f in fn])
            vals = {"REPLICATE": F[:, 0], "REPL_CALL": F[:, 1], "SCREENDEG": F[:, 2]}
            for m, mat in mats.items():
                vals[m] = np.asarray(mat[pairs[:, 0], pairs[:, 1]], dtype=np.float64)
            dsyn = deg[pairs[:, 0]] + deg[pairs[:, 1]]
            dscr = F[:, 2]
            dgen = cv_gene_effect(e, pairs, args.seed)
            w = {"unmatched": np.ones(len(y))}
            for an, d in (("syn_matched", dsyn), ("screen_matched", dscr),
                          ("gene_matched", dgen)):
                fn_w = match_weights if an == "syn_matched" else exact_or_quantile_weights
                keep, wn = fn_w(d[y == 1], d[y == 0], args.bins)
                ww = np.zeros(len(y))
                ww[np.where(y == 1)[0][keep]] = 1.0
                ww[y == 0] = wn
                w[an] = ww
            targets.append({"name": name, "pairs": pairs, "y": y, "vals": vals, "w": w,
                            "coverage": (len(fp) + len(fn)) / float(len(pos) + len(neg)),
                            "n_pos": len(fp), "n_neg": len(fn), "n_other": len(others)})
        if not targets:
            continue
        genes = np.unique(np.concatenate([t["pairs"].ravel() for t in targets]))
        idx = [np.searchsorted(genes, t["pairs"]) for t in targets]
        rng = np.random.RandomState(args.seed + int(study) % 1000)
        mults = [np.bincount(rng.randint(0, len(genes), len(genes)),
                             minlength=len(genes)).astype(float) for _ in range(args.boot)]
        for an in ANALYSES:
            point = {}
            per_t = {}
            for t in targets:
                per_t[t["name"]] = {m: wauc(t["y"], t["vals"][m], t["w"][an]) for m in predictors}
            for m in predictors:
                point[m] = np.nanmean([per_t[t["name"]][m] for t in targets])
            draws = {m: np.full(args.boot, np.nan) for m in predictors}
            tdraws = {t["name"]: {m: np.full(args.boot, np.nan) for m in predictors}
                      for t in targets}
            for b, mult in enumerate(mults):
                per = {m: [] for m in predictors}
                for t, ix in zip(targets, idx):
                    ww = t["w"][an] * mult[ix[:, 0]] * mult[ix[:, 1]]
                    for m in predictors:
                        v = wauc(t["y"], t["vals"][m], ww)
                        per[m].append(v)
                        tdraws[t["name"]][m][b] = v
                for m in predictors:
                    draws[m][b] = np.nanmean(per[m])
            for t in targets:
                for m in predictors:
                    d = tdraws[t["name"]][m]
                    d = d[np.isfinite(d)]
                    base = tdraws[t["name"]][args.baseline]
                    dd = (tdraws[t["name"]][m] - base)
                    dd = dd[np.isfinite(dd)]
                    strata_rows.append({
                        "analysis": an, "study": study, "stratum": t["name"], "predictor": m,
                        "n_pos": t["n_pos"], "n_neg": t["n_neg"], "n_other_lines": t["n_other"],
                        "coverage": t["coverage"], "auroc": per_t[t["name"]][m],
                        "lo": np.percentile(d, 2.5) if len(d) else np.nan,
                        "hi": np.percentile(d, 97.5) if len(d) else np.nan,
                        "diff_vs_base": per_t[t["name"]][m] - per_t[t["name"]][args.baseline],
                        "diff_lo": np.percentile(dd, 2.5) if len(dd) else np.nan,
                        "diff_hi": np.percentile(dd, 97.5) if len(dd) else np.nan})
            for m in predictors:
                d = draws[m][np.isfinite(draws[m])]
                dd = draws[m] - draws[args.baseline]
                dd = dd[np.isfinite(dd)]
                study_rows.append({
                    "analysis": an, "study": study, "predictor": m, "n_strata": len(targets),
                    "n_pos": int(sum(t["n_pos"] for t in targets)), "n_genes": len(genes),
                    "auroc": point[m], "se": d.std(ddof=1), "lo": np.percentile(d, 2.5),
                    "hi": np.percentile(d, 97.5), "diff": point[m] - point[args.baseline],
                    "diff_se": dd.std(ddof=1) if len(dd) > 1 else np.nan,
                    "diff_lo": np.percentile(dd, 2.5) if len(dd) else np.nan,
                    "diff_hi": np.percentile(dd, 97.5) if len(dd) else np.nan})
            print("%-14s %-9s strata %2d genes %5d  %s" % (
                an, study, len(targets), len(genes),
                "  ".join("%s %.3f" % (m, point[m]) for m in predictors)), flush=True)

    def write(path, rows):
        cols = list(rows[0].keys())
        with open(path, "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for r in rows:
                fh.write("\t".join(("%.6f" % r[c]) if isinstance(r[c], float) else str(r[c])
                                   for c in cols) + "\n")

    write(args.out_stratum, strata_rows)
    write(args.out_study, study_rows)
    meta = []
    for an in ANALYSES:
        for m in predictors:
            rs = [r for r in study_rows if r["analysis"] == an and r["predictor"] == m]
            for qty, ek, sk, lk, hk, ref in (("auroc", "auroc", "se", "lo", "hi", 0.5),
                                             ("diff_vs_base", "diff", "diff_se",
                                              "diff_lo", "diff_hi", 0.0)):
                if qty == "diff_vs_base" and m == args.baseline:
                    continue
                ok = [r for r in rs if np.isfinite(r[sk]) and r[sk] > 0]
                if not ok:
                    continue
                pooled, pse, tau2, i2 = random_effects([r[ek] for r in ok], [r[sk] for r in ok])
                meta.append({"analysis": an, "predictor": m, "quantity": qty,
                             "k_studies": len(ok), "pooled": pooled,
                             "lo": pooled - 1.96 * pse, "hi": pooled + 1.96 * pse,
                             "tau2": tau2, "i2": i2,
                             "n_studies_lo_gt": sum(r[lk] > ref for r in ok),
                             "n_studies_hi_lt": sum(r[hk] < ref for r in ok)})
                print("META %-14s %-10s %-12s k=%d pooled %.3f [%.3f, %.3f]" % (
                    an, m, qty, len(ok), pooled, pooled - 1.96 * pse, pooled + 1.96 * pse))
    write(args.out_meta, meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
