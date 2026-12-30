#!/usr/bin/env python
"""Apply the minimal edits SL_benchmark needs to run here. Idempotent."""

from __future__ import absolute_import, print_function

import argparse
import io
import os
import sys

EDITS = [
    ("src/preprocess.py",
     "    hit_list = np.asfarray(hit_list)[:topk]",
     "    hit_list = np.asarray(hit_list, dtype=float)[:topk]",
     "np.asfarray was removed in numpy 2"),
    ("src/models/grsmf.py",
     "            U_old,X, W = np.mat(U_old),np.mat(X), np.mat(W)",
     "            U_old,X, W = np.asmatrix(U_old),np.asmatrix(X), np.asmatrix(W)",
     "np.mat was removed in numpy 2"),
    ("src/preprocess.py",
     "        if cell_line in ['k562','a549','293t','hela','merged']:",
     "        if cell_line in ['k562','a549','293t','hela','merged'] or "
     "cell_line.startswith(('k562_','jurkat_','22rv1_','rpe1_','a549_',"
     "'hela_','hs936t_','mel202_','pk1_','ipc298_','patu8988s_','meljuso_',"
     "'hs944t_','gi1_','mewo_','hsc5_','pc9_','a375_','ovcar8_','293t_',"
     "'ht29_','786o_')):",
     "accept study-qualified cell line names"),
    ("src/models/grsmf.py",
     "        lowest_score = Inf",
     "        lowest_score = float('inf')",
     "numpy.Inf was removed in numpy 2"),
    ("src/models/grsmf.py",
     "            err = (abs(self.U - U_old)).sum(axis=0).sum(axis=1)",
     "            err = (np.abs(self.U - U_old)).sum(axis=0).sum(axis=1)",
     "scipy>=1.15 star-export shadows builtin abs"),
    ("src/models/kg4sl.py",
     "initializer=tf.contrib.layers.xavier_initializer(), name='weights')",
     "initializer=tf.compat.v1.glorot_uniform_initializer(), name='weights')",
     "tf.contrib was removed in TF2; same Glorot-uniform initializer"),
    ("src/models/kg4sl.py",
     "        return tf.contrib.layers.xavier_initializer()",
     "        return tf.compat.v1.glorot_uniform_initializer()",
     "tf.contrib was removed in TF2; same Glorot-uniform initializer"),
    ("src/preprocess.py",
     "    n_relations = len(set(kg_wo_sl['type(r)']))",
     "    n_relations = int(kg_wo_sl['type(r)'].max()) + 1",
     "relation ids run 4..27; 24 rows left ids 24-27 out of range "
     "(zeroed silently on GPU, error on CPU)"),
    ("src/train/train_kg4sl.py",
     "tf.get_default_graph().finalize()",
     "tf.compat.v1.get_default_graph().finalize()",
     "tf.get_default_graph moved to tf.compat.v1 in TF2"),
    ("src/models/mge4sl.py",
     "    def __init__(self, num_nodes, sl_data,nosl_data):\n",
     "    def __init__(self, num_nodes, sl_data,nosl_data):\n        super().__init__()\n",
     "PyG 2.x Data subclasses must call Data.__init__"),
    ("src/models/mge4sl.py",
     "    def __init__(self, num_nodes, kg_data, types):\n",
     "    def __init__(self, num_nodes, kg_data, types):\n        super().__init__()\n",
     "PyG 2.x Data subclasses must call Data.__init__"),
    ("src/train/train_slgnn.py",
     "                logits_train = torch.cat((logits_train, logits))",
     "                logits_train = torch.cat((logits_train, logits.detach()))",
     "logits_train is never read; keeping its autograd history held every "
     "batch graph of an epoch in memory"),
    ("src/train/train_cmfw.py",
     "initializer=tf.contrib.layers.xavier_initializer())",
     "initializer=tf.glorot_uniform_initializer())",
     "tf.contrib was removed in TF2; same Glorot-uniform initializer"),
    ("src/models/ptgnn.py",
     "tf.contrib.layers.flatten(",
     "tf.layers.flatten(",
     "tf.contrib was removed in TF2; same flatten layer"),
    ("src/train/train_gcatsl.py",
     "        if not os.path.exists(path_global):",
     "        if not os.path.exists(path_global + '.npy'):",
     "global neighbour matrix stored as .npy instead of a 9845 x 9845 text file"),
    ("src/train/train_gcatsl.py",
     "            np.savetxt(path_global, interaction_global)",
     "            np.save(path_global + '.npy', interaction_global)",
     "global neighbour matrix stored as .npy instead of a 9845 x 9845 text file"),
    ("src/train/train_gcatsl.py",
     "        interaction_global = np.loadtxt(path_global)",
     "        interaction_global = np.load(path_global + '.npy')",
     "global neighbour matrix stored as .npy instead of a 9845 x 9845 text file"),
    ("src/train/train_gcatsl.py",
     "        if build_premat==1:\n            continue\n",
     "        if build_premat==1:\n            build_premat=0\n",
     "train in the same run after building the global neighbour matrix"),
    ("src/utils/gcatsl_utils.py",
     "        t = (1 - p) * (np.dot(interaction, pre_t)) + p * origi_matrix\n        pre_t = t\n",
     "        t = (1 - p) * (np.dot(interaction, pre_t)) + p * origi_matrix\n        if np.max(np.abs(t - pre_t)) <= 1e-12:\n            break\n        pre_t = t\n",
     "stop once the walk has converged (largest change at most 1e-12); 1000 fixed iterations took 5.3 h on Kaggle"),
]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--revert", action="store_true")
    args = p.parse_args(argv)

    root = os.path.abspath(args.repo)
    changed = 0
    for rel, old, new, why in EDITS:
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            print("MISSING %s" % rel)
            continue
        text = io.open(path, encoding="utf-8").read()
        a, b = (new, old) if args.revert else (old, new)
        if b in text:
            print("ok      %-24s %s" % (rel, why))
            continue
        if a not in text:
            print("SKIP    %-24s pattern not found" % rel)
            continue
        io.open(path, "w", encoding="utf-8").write(text.replace(a, b))
        print("patched %-24s %s" % (rel, why))
        changed += 1
    print("%d file edit(s) applied" % changed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
