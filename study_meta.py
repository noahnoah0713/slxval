import argparse
import collections
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gene_bootstrap import subsample, wauc
from matched_eval import weights as match_weights


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--baseline", default="DEG")
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--match", choices=["sum", "joint"], default="sum",
                   help="match on the summed degree of the two genes, or jointly on the "
                        "smaller and larger degree (bins per axis = --bins)")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out-study", required=True)
    p.add_argument("--out-meta", required=True)
    p.add_argument("--exclude", default="")
    return p.parse_args(argv)


def load_matrix(path):
    return np.load(path, mmap_mode="r")


def random_effects(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float)
    w = 1.0 / se ** 2
    fixed = np.sum(w * est) / np.sum(w)
    q = np.sum(w * (est - fixed) ** 2)
    df = len(est) - 1
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - df) / c) if df > 0 else 0.0
    wr = 1.0 / (se ** 2 + tau2)
    pooled = np.sum(wr * est) / np.sum(wr)
    pse = np.sqrt(1.0 / np.sum(wr))
    i2 = max(0.0, (q - df) / q) if q > 0 else 0.0
    return pooled, pse, tau2, i2


def joint_weights(pos_deg, neg_deg, bins):
    def cells(d, edges):
        b = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, len(edges) - 2)
        inside = (d >= edges[0]) & (d < edges[-1])
        return b, inside
    lo_p, hi_p = pos_deg.min(axis=1), pos_deg.max(axis=1)
    lo_n, hi_n = neg_deg.min(axis=1), neg_deg.max(axis=1)
    ids_p, ids_n, ok_n = [], [], np.ones(len(neg_deg), bool)
    for vp, vn in ((lo_p, lo_n), (hi_p, hi_n)):
        edges = np.unique(np.quantile(vp, np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            edges = np.array([vp.min(), vp.max() + 1e-9])
        edges[-1] = np.nextafter(edges[-1], np.inf)
        bp, _ = cells(vp, edges)
        bn, inside = cells(vn, edges)
        ids_p.append(bp)
        ids_n.append(bn)
        ok_n &= inside
    cp_id = ids_p[0] * (bins + 1) + ids_p[1]
    cn_id = ids_n[0] * (bins + 1) + ids_n[1]
    k = (bins + 1) ** 2
    cp = np.bincount(cp_id, minlength=k).astype(float)
    cn = np.bincount(cn_id[ok_n], minlength=k).astype(float)
    keep_pos = cn[cp_id] > 0
    wn = np.zeros(len(neg_deg))
    ok = ok_n & (cp[cn_id] > 0)
    wn[ok] = (cp[cn_id[ok]] / cp[cn > 0].sum()) / cn[cn_id[ok]]
    wn *= keep_pos.sum() / wn.sum() if wn.sum() > 0 else 0
    return keep_pos, wn


def stratum_sets(eval_dir, name, deg, seed, bins, min_pos, match="sum"):
    e = np.load(os.path.join(eval_dir, name + ".npz"))
    pos = np.asarray(e["eval_pos"]).reshape(-1, 2)
    neg = np.asarray(e["eval_neg"]).reshape(-1, 2)
    if len(pos) < min_pos or len(neg) == 0:
        return None
    rng = np.random.RandomState(seed)
    neg11 = subsample(rng, neg, len(pos))
    if match == "joint":
        keep, wn = joint_weights(deg[pos].astype(float), deg[neg].astype(float), bins)
    else:
        dp = (deg[pos[:, 0]] + deg[pos[:, 1]]).astype(float)
        dn = (deg[neg[:, 0]] + deg[neg[:, 1]]).astype(float)
        keep, wn = match_weights(dp, dn, bins)
    return {
        "clean_1to1": (pos, neg11, np.ones(len(pos)), np.ones(len(neg11))),
        "matched": (pos[keep], neg[wn > 0], np.ones(int(keep.sum())), wn[wn > 0]),
    }


def main(argv=None):
    args = parse_args(argv)
    train = np.load(os.path.join(args.eval_dir, "train.npz"))
    tp = np.asarray(train["train_pos"]).reshape(-1, 2)
    deg = np.bincount(tp.ravel(), minlength=int(train["num_node"][0]))
    mats = {}
    for item in args.scores:
        name, path = item.split("=", 1)
        mats[name] = load_matrix(path)
    models = list(mats)
    excluded = set(x for x in args.exclude.split(",") if x)

    names = sorted(os.path.splitext(os.path.basename(f))[0]
                   for f in glob.glob(os.path.join(args.eval_dir, "*.npz"))
                   if not f.endswith("train.npz"))
    by_study = collections.defaultdict(list)
    for n in names:
        by_study[n.rsplit("_", 1)[1]].append(n)

    study_rows = []
    for analysis in ("clean_1to1", "matched"):
        for study in sorted(by_study):
            if study in excluded:
                continue
            strata = []
            for n in sorted(by_study[study]):
                sets = stratum_sets(args.eval_dir, n, deg, args.seed, args.bins,
                                    args.min_pos, match=args.match)
                if sets is None:
                    continue
                p, q, wp, wq = sets[analysis]
                if len(p) < args.min_pos or len(q) < 2:
                    continue
                pairs = np.vstack([p, q])
                strata.append((n, pairs, np.r_[np.ones(len(p)), np.zeros(len(q))],
                               np.r_[wp, wq]))
            if not strata:
                continue
            genes = np.unique(np.concatenate([s[1].ravel() for s in strata]))
            idx = [np.searchsorted(genes, s[1]) for s in strata]
            scores = [{m: np.asarray(mats[m][s[1][:, 0], s[1][:, 1]], dtype=np.float64)
                       for m in models} for s in strata]
            point = {m: np.mean([wauc(s[2], sc[m], s[3])
                                 for s, sc in zip(strata, scores)]) for m in models}
            draws = {m: np.empty(args.boot) for m in models}
            rng = np.random.RandomState(args.seed + 7)
            for b in range(args.boot):
                mult = np.bincount(rng.randint(0, len(genes), len(genes)),
                                   minlength=len(genes)).astype(float)
                per = {m: [] for m in models}
                for s, sc, ix in zip(strata, scores, idx):
                    w = s[3] * mult[ix[:, 0]] * mult[ix[:, 1]]
                    for m in models:
                        per[m].append(wauc(s[2], sc[m], w))
                for m in models:
                    draws[m][b] = np.nanmean(per[m])
            ok = np.all([np.isfinite(draws[m]) for m in models], axis=0)
            for m in models:
                d = draws[m][ok]
                lo, hi = np.percentile(d, [2.5, 97.5])
                row = {"analysis": analysis, "study": study, "model": m,
                       "n_strata": len(strata),
                       "n_pos": int(sum(s[2].sum() for s in strata)),
                       "n_genes": len(genes), "auroc": point[m],
                       "se": d.std(ddof=1), "lo": lo, "hi": hi}
                if m != args.baseline:
                    diff = d - draws[args.baseline][ok]
                    row.update(diff=point[m] - point[args.baseline],
                               diff_se=diff.std(ddof=1),
                               diff_lo=np.percentile(diff, 2.5),
                               diff_hi=np.percentile(diff, 97.5))
                study_rows.append(row)
            print("%-10s %-9s strata %2d genes %5d  %s" % (
                analysis, study, len(strata), len(genes),
                "  ".join("%s %.3f" % (m, point[m]) for m in models)), flush=True)

    cols = ["analysis", "study", "model", "n_strata", "n_pos", "n_genes", "auroc",
            "se", "lo", "hi", "diff", "diff_se", "diff_lo", "diff_hi"]
    with open(args.out_study, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in study_rows:
            fh.write("\t".join(("%.6f" % r[c]) if isinstance(r.get(c), float)
                               else str(r.get(c, "")) for c in cols) + "\n")

    meta_cols = ["analysis", "model", "quantity", "k_studies", "pooled", "lo", "hi",
                 "tau2", "i2", "n_studies_lo_gt", "n_studies_hi_lt"]
    with open(args.out_meta, "w") as fh:
        fh.write("\t".join(meta_cols) + "\n")
        for analysis in ("clean_1to1", "matched"):
            for m in models:
                rs = [r for r in study_rows if r["analysis"] == analysis and r["model"] == m]
                for qty, ek, sk, lk, hk, ref in (("auroc", "auroc", "se", "lo", "hi", 0.5),
                                                 ("diff_vs_base", "diff", "diff_se",
                                                  "diff_lo", "diff_hi", 0.0)):
                    if qty == "diff_vs_base" and m == args.baseline:
                        continue
                    est = [r[ek] for r in rs]
                    se = [r[sk] for r in rs]
                    pooled, pse, tau2, i2 = random_effects(est, se)
                    vals = [analysis, m, qty, str(len(rs)), "%.6f" % pooled,
                            "%.6f" % (pooled - 1.96 * pse), "%.6f" % (pooled + 1.96 * pse),
                            "%.6f" % tau2, "%.3f" % i2,
                            str(sum(r[lk] > ref for r in rs)),
                            str(sum(r[hk] < ref for r in rs))]
                    fh.write("\t".join(vals) + "\n")
                    print("META %-10s %-7s %-12s k=%d pooled %.3f [%.3f, %.3f] I2 %.2f "
                          "studies above %d below %d" % (
                              analysis, m, qty, len(rs), pooled, pooled - 1.96 * pse,
                              pooled + 1.96 * pse, i2, sum(r[lk] > ref for r in rs),
                              sum(r[hk] < ref for r in rs)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
