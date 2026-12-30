#!/usr/bin/env python
"""Prediction of shared versus line-specific SL calls within multi-line studies.

For every stratum of a study that screened the same pairs in two or more cell
lines, each clean positive is labelled

  shared         called SL in every line of the study that tested it,
  line_specific  called SL in this line only, although at least one other
                 line of the study tested it,

and pairs tested in this line alone are left out. Each group of positives is
scored against the stratum's clean negatives, unmatched and matched on the
summed SynLethDB training degree. Strata are averaged with equal weight within
each study and over all studies; intervals come from a gene-level bootstrap.
"""

import argparse
import collections
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matched_eval import weights as match_weights


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--min-pos", type=int, default=10)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def pairs(e, keys):
    return [tuple(x) for k in keys for x in np.asarray(e[k]).reshape(-1, 2).tolist()]


def wauc(sp, sn, wp, wn):
    if wp.sum() <= 0 or wn.sum() <= 0:
        return np.nan
    s = np.r_[sp, sn]
    w = np.r_[wp, wn]
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    order = np.argsort(s, kind="mergesort")
    s, w, y = s[order], w[order], y[order]
    wneg = w * (1 - y)
    cn = np.r_[0, np.cumsum(wneg)]
    lo = np.searchsorted(s, s, side="left")
    hi = np.searchsorted(s, s, side="right")
    num = np.sum(w * y * (cn[lo] + 0.5 * (cn[hi] - cn[lo])))
    return num / (np.sum(w * y) * np.sum(wneg))


def main(argv=None):
    args = parse_args(argv)
    t = np.load(os.path.join(args.eval_dir, "train.npz"))
    n = int(t["num_node"][0])
    deg = np.bincount(np.asarray(t["train_pos"]).ravel(), minlength=n).astype(float)
    files = {os.path.splitext(os.path.basename(f))[0]: f
             for f in glob.glob(os.path.join(args.eval_dir, "*.npz"))
             if not f.endswith("train.npz")}
    by_study = collections.defaultdict(list)
    for name in files:
        by_study[name.rsplit("_", 1)[1]].append(name)
    calls = {}
    for name, f in files.items():
        e = np.load(f)
        pos = set(pairs(e, ["eval_pos", "eval_pos_leaked"]))
        neg = set(pairs(e, ["eval_neg", "eval_neg_conflict"])) - pos
        calls[name] = (pos, neg)
    mats = {}
    for item in args.scores:
        k, path = item.split("=", 1)
        mats[k] = np.load(path, mmap_mode="r")
    units = []
    for study, names in sorted(by_study.items()):
        if len(names) < 2:
            continue
        for name in sorted(names):
            e = np.load(files[name])
            cp = np.asarray(e["eval_pos"]).reshape(-1, 2)
            cn = np.asarray(e["eval_neg"]).reshape(-1, 2)
            if len(cp) == 0 or len(cn) == 0:
                continue
            groups = {"shared": [], "line_specific": []}
            for p in map(tuple, cp.tolist()):
                tested = [o for o in names if o != name and (p in calls[o][0] or p in calls[o][1])]
                if not tested:
                    continue
                n_sl = sum(p in calls[o][0] for o in tested)
                if n_sl == len(tested):
                    groups["shared"].append(p)
                elif n_sl == 0:
                    groups["line_specific"].append(p)
            for g, plist in groups.items():
                if len(plist) < args.min_pos:
                    continue
                gp = np.asarray(plist, dtype=np.int64)
                dp = deg[gp[:, 0]] + deg[gp[:, 1]]
                dn = deg[cn[:, 0]] + deg[cn[:, 1]]
                keep, wn = match_weights(dp, dn, args.bins)
                units.append(dict(study=study, stratum=name, group=g, pos=gp, neg=cn,
                                  wp_m=keep.astype(float), wn_m=wn,
                                  sp={k: np.asarray(m[gp[:, 0], gp[:, 1]], float) for k, m in mats.items()},
                                  sn={k: np.asarray(m[cn[:, 0], cn[:, 1]], float) for k, m in mats.items()}))
    genes = np.unique(np.concatenate([np.r_[u["pos"].ravel(), u["neg"].ravel()] for u in units]))
    for u in units:
        u["ip"] = np.searchsorted(genes, u["pos"])
        u["in"] = np.searchsorted(genes, u["neg"])
    rng = np.random.RandomState(args.seed)
    mults = [np.ones(len(genes))] + [np.bincount(rng.randint(0, len(genes), len(genes)),
                                                 minlength=len(genes)).astype(float)
                                     for _ in range(args.boot)]
    rows = []
    studies = sorted({u["study"] for u in units}) + ["ALL"]
    for an in ("unmatched", "matched"):
        for g in ("shared", "line_specific"):
            for k in mats:
                for study in studies:
                    sel = [u for u in units if u["group"] == g and (study == "ALL" or u["study"] == study)]
                    if not sel:
                        continue
                    draws = []
                    for m in mults:
                        per_study = collections.defaultdict(list)
                        for u in sel:
                            wp = m[u["ip"][:, 0]] * m[u["ip"][:, 1]]
                            wn = m[u["in"][:, 0]] * m[u["in"][:, 1]]
                            if an == "matched":
                                wp = wp * u["wp_m"]
                                wn = wn * u["wn_m"]
                            per_study[u["study"]].append(wauc(u["sp"][k], u["sn"][k], wp, wn))
                        vals = [np.nanmean(v) for v in per_study.values() if np.isfinite(v).any()]
                        draws.append(np.mean(vals) if vals else np.nan)
                    d = np.asarray(draws[1:])
                    d = d[np.isfinite(d)]
                    rows.append((an, g, k, study, len(sel), int(sum(len(u["pos"]) for u in sel)),
                                 draws[0], np.percentile(d, 2.5) if len(d) else np.nan,
                                 np.percentile(d, 97.5) if len(d) else np.nan))
                print("%-9s %-13s %-10s ALL %.3f [%.3f, %.3f]" % (an, g, k, *rows[-1][6:]), flush=True)
    with open(args.out, "w") as fh:
        fh.write("analysis\tgroup\tpredictor\tstudy\tn_strata\tn_pos\tauroc\tlo\thi\n")
        for r in rows:
            fh.write("%s\t%s\t%s\t%s\t%d\t%d\t%.6f\t%.6f\t%.6f\n" % r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
