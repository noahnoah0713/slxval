import argparse
import collections
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score

STUDY = "34857952"
THRESHOLDS = (1, 3, 6)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--scores", nargs="+", required=True, help="name=path")
    p.add_argument("--n-random", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def pairs(a):
    return set(map(tuple, np.asarray(a).reshape(-1, 2).tolist()))


def as_array(s):
    return np.asarray(sorted(s), dtype=np.int64).reshape(-1, 2)


def main(argv=None):
    args = parse_args(argv)
    manifest = json.load(open(os.path.join(args.eval_dir, "manifest.json")))
    train = np.load(os.path.join(args.eval_dir, "train.npz"))
    syn = pairs(np.r_[train["train_pos"].reshape(-1, 2),
                      train["valid_pos"].reshape(-1, 2)])
    lines = sorted(m["name"] for m in manifest if m["study"] == STUDY)

    pos, tested = {}, {}
    for n in lines:
        d = np.load(os.path.join(args.eval_dir, n + ".npz"))
        pos[n] = pairs(d["eval_pos"]) | pairs(d["eval_pos_leaked"])
        tested[n] = pos[n] | pairs(d["eval_neg"]) | pairs(d["eval_neg_conflict"])
    lib = set.union(*tested.values())
    common = set.intersection(*tested.values())
    print("%s: %d strata, mapped library pairs %d (tested in all lines %d), genes %d"
          % (STUDY, len(lines), len(lib), len(common),
             len(set(itertools.chain.from_iterable(lib)))))

    calls = collections.Counter(sum(p in pos[n] for n in lines) for p in common)
    print("lines calling SL per pair:", dict(sorted(calls.items())))

    jac, exp = [], []
    for a, b in itertools.combinations(lines, 2):
        jac.append(len(pos[a] & pos[b]) / len(pos[a] | pos[b]))
        pa = len(pos[a]) / len(tested[a])
        pb = len(pos[b]) / len(tested[b])
        exp.append(pa * pb / (pa + pb - pa * pb))
    print("pairwise Jaccard median %.3f (range %.3f-%.3f), independence median %.3f"
          % (np.median(jac), min(jac), max(jac), np.median(exp)))

    in_syn = lib & syn
    k_syn = {p: sum(p in pos[n] for n in lines) for p in in_syn}
    k_oth = {p: sum(p in pos[n] for n in lines) for p in lib - syn}
    a = sum(k_syn.values())
    b = sum(k_oth.values())
    na, nb = len(in_syn) * len(lines), len(k_oth) * len(lines)
    print("SynLethDB positives in library %d; SL call rate %.3f vs others %.3f "
          "(pooled over lines, Fisher OR %.2f p=%.2g)"
          % (len(in_syn), a / na, b / nb,
             *fisher_exact([[a, na - a], [b, nb - b]])))
    print("mean lines SL per pair: SynLethDB positives %.2f, others %.2f"
          % (np.mean(list(k_syn.values())), np.mean(list(k_oth.values()))))

    if not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir)
    np.savez_compressed(os.path.join(args.out_dir, "train.npz"),
                        **{k: train[k] for k in train.files})
    clean = lib - syn
    zero = {p for p in clean if k_oth[p] == 0}
    for thr in THRESHOLDS:
        sl = {p for p in clean if k_oth[p] >= thr}
        np.savez_compressed(
            os.path.join(args.out_dir, "para_ge%d.npz" % thr),
            eval_pos=as_array(sl), eval_neg=as_array(zero),
            eval_neg_conflict=as_array(()), eval_pos_leaked=as_array(()))
        print("consensus set para_ge%d: %d SL in >=%d lines vs %d SL in no line"
              % (thr, len(sl), thr, len(zero)))

    lib_arr = as_array(clean)
    genes = np.unique(lib_arr)
    rng = np.random.RandomState(args.seed)
    rand = set()
    while len(rand) < args.n_random:
        x, y = sorted(rng.choice(genes, 2, replace=False).tolist())
        if (x, y) not in lib and (x, y) not in syn:
            rand.add((x, y))
    rand = as_array(rand)
    y = np.r_[np.ones(len(lib_arr)), np.zeros(len(rand))]
    print("library pairs (not in SynLethDB) %d vs random pairs among the same "
          "%d genes %d:" % (len(lib_arr), len(genes), len(rand)))
    for item in args.scores:
        name, path = item.split("=", 1)
        s = np.load(path, mmap_mode="r")
        x = np.r_[s[lib_arr[:, 0], lib_arr[:, 1]], s[rand[:, 0], rand[:, 1]]]
        print("  %-7s AUROC %.3f" % (name, roc_auc_score(y, x)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
