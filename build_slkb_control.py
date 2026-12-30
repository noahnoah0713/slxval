import argparse
import glob
import json
import os
import sys

import numpy as np

NUM_NODE = 9845


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--source", default="k562_30033366")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--valid-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--also-exclude", default=None)
    return p.parse_args(argv)


def pairs(a):
    return set(map(tuple, np.asarray(a).reshape(-1, 2).tolist()))


def as_array(s):
    return np.asarray(sorted(s), dtype=np.int64).reshape(-1, 2)


def split(items, rng, valid_frac, test_frac):
    items = sorted(items)
    order = rng.permutation(len(items))
    n_va = int(round(len(items) * valid_frac))
    n_te = int(round(len(items) * test_frac))
    te = {items[i] for i in order[:n_te]}
    va = {items[i] for i in order[n_te:n_te + n_va]}
    tr = {items[i] for i in order[n_te + n_va:]}
    return tr, va, te


def main(argv=None):
    args = parse_args(argv)
    rng = np.random.RandomState(args.seed)
    src = np.load(os.path.join(args.eval_dir, args.source + ".npz"))
    pos = pairs(src["eval_pos"]) | pairs(src["eval_pos_leaked"])
    neg = (pairs(src["eval_neg"]) | pairs(src["eval_neg_conflict"])) - pos
    tr_p, va_p, te_p = split(pos, rng, args.valid_frac, args.test_frac)
    tr_n_all, va_n_all, te_n = split(neg, rng, args.valid_frac, args.test_frac)
    pick = lambda s, n: {sorted(s)[i] for i in rng.choice(len(s), n, replace=False)}
    tr_n = pick(tr_n_all, len(tr_p))
    va_n = pick(va_n_all, len(va_p))
    used = tr_p | va_p | tr_n | va_n
    other = set()
    if args.also_exclude:
        t = np.load(args.also_exclude)
        other = pairs(np.r_[t["train_pos"].reshape(-1, 2), t["valid_pos"].reshape(-1, 2),
                            t["train_neg"].reshape(-1, 2), t["valid_neg"].reshape(-1, 2)])
        te_p, te_n = te_p - other, te_n - other

    if not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir)
    np.savez_compressed(os.path.join(args.out_dir, "train.npz"),
                        train_pos=as_array(tr_p), train_neg=as_array(tr_n),
                        valid_pos=as_array(va_p), valid_neg=as_array(va_n),
                        num_node=np.asarray([NUM_NODE]))
    manifest = [{"name": "train", "train_pos": len(tr_p), "train_neg": len(tr_n),
                 "valid_pos": len(va_p), "valid_neg": len(va_n)}]
    held = args.source.split("_")[0] + "_heldout"
    np.savez_compressed(os.path.join(args.out_dir, held + ".npz"),
                        eval_pos=as_array(te_p), eval_neg=as_array(te_n),
                        eval_neg_conflict=as_array(()),
                        eval_pos_leaked=as_array(()))
    manifest.append({"name": held, "eval_pos": len(te_p), "eval_neg": len(te_n)})
    print("source %s: train %d/%d, valid %d/%d, held-out test %d/%d"
          % (args.source, len(tr_p), len(tr_n), len(va_p), len(va_n),
             len(te_p), len(te_n)))

    for f in sorted(glob.glob(os.path.join(args.eval_dir, "*.npz"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if name in ("train", args.source):
            continue
        e = np.load(f)
        p = (pairs(e["eval_pos"]) | pairs(e["eval_pos_leaked"]))
        n = (pairs(e["eval_neg"]) | pairs(e["eval_neg_conflict"])) - p
        leak = p & (used | other)
        conf = n & (tr_p | va_p)
        p_clean, n_clean = p - used - other, n - used - other
        np.savez_compressed(f.replace(args.eval_dir, args.out_dir),
                            eval_pos=as_array(p_clean), eval_neg=as_array(n_clean),
                            eval_neg_conflict=as_array(conf),
                            eval_pos_leaked=as_array(leak))
        manifest.append({"name": name, "eval_pos": len(p_clean),
                         "eval_neg": len(n_clean), "removed_pos": len(p - p_clean),
                         "removed_neg": len(n - n_clean)})
        if p - p_clean:
            print("%-22s pos %5d neg %6d  (removed %d pos / %d neg seen in training)"
                  % (name, len(p_clean), len(n_clean), len(p - p_clean),
                     len(n - n_clean)))
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
