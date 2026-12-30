#!/usr/bin/env python
"""Train one CPU model once on SynLethDB and score every SLKB stratum.

Designed for a Kaggle CPU notebook.  The bundle supplies code, the shared
training set and per-stratum evaluation sets; the three large similarity
matrices are found anywhere under the input directory by file name.

Every stratum shares the same training data, so a single trained score
matrix is evaluated against all of them with the published ``cal_metrics``.
"""

from __future__ import absolute_import, division, print_function

import argparse
import glob
import importlib
import json
import os
import platform
import shutil
import sys
import time

import numpy as np

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.dirname(os.path.dirname(HERE))

LARGE = {
    "final_gosim_bp_from_r_9845.npy": "final_gosim_bp_from_r_9845.npy",
    "final_gosim_cc_from_r_9845.npy": "final_gosim_cc_from_r_9845.npy",
    "ppi_topo_sim_matrix.npy": "sl2mf_data/ppi_topo_sim_matrix.npy",
}
SMALL = {
    "human_sl_6460.csv": "human_sl_6460.csv",
    "human_sl_9845.csv": "human_sl_9845.csv",
    "meta_table_9845.csv": "meta_table_9845.csv",
    "all_uni_id_cut.npy": "wo_compt/all_uni_id_cut.npy",
    "ppi_sparse_upper_matrix_without_sl_relation_9845.npz":
        "ppi_sparse_upper_matrix_without_sl_relation_9845.npz",
}
OPTIONAL = {
    "entities.tsv": "nsf4sl_data/entities.tsv",
    "kg_TransE_l2_entity.npy": "kg_TransE_l2_entity.npy",
    "fin_kg_wo_sl_9845.csv": "fin_kg_wo_sl_9845.csv",
    "mge4sl_processed_data.csv": "mge4sl_processed_data.csv",
    "ptgnn_encod_by_word_sl_9845_800.npy": "ptgnn_data/ptgnn_encod_by_word_sl_9845_800.npy",
    "trained_word_embedding.npy": "ptgnn_data/trained_word_embedding.npy",
}
TRAINERS = {"SL2MF": "train.train_sl2mf", "GRSMF": "train.train_grsmf",
            "DDGCN": "train.train_ddgcn", "NSF4SL": "train.train_nsf4sl",
            "KG4SL": "train.train_kg4sl", "MGE4SL": "train.train_mge4sl",
            "SLGNN": "train.train_slgnn", "CMFW": "train.train_cmfw",
            "GCATSL": "train.train_gcatsl", "SLMGAE": "train.train_slmgae",
            "PTGNN": "train.train_ptgnn"}
TF1_GRAPH = {"KG4SL"}
TF1_LEGACY = {"CMFW", "GCATSL", "SLMGAE", "PTGNN"}
METRICS = ["AUROC", "F1", "AUPR", "NDCG10", "NDCG20", "NDCG50",
           "Recall10", "Recall20", "Recall50", "Precision10", "Precision20",
           "Precision50", "MAP10", "MAP20", "MAP50"]
PRIMARY = ["k562_30033366", "jurkat_30033366", "22rv1_36060092"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="SL2MF", choices=sorted(TRAINERS))
    p.add_argument("--input-root", default="/kaggle/input")
    p.add_argument("--work", default="/kaggle/working/run")
    p.add_argument("--min-pos", type=int, default=15)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--no-save-scores", action="store_true")
    p.add_argument("--setup-only", action="store_true")
    p.add_argument("--scores-from", default=None)
    p.add_argument("--eval-dir", default=None)
    p.add_argument("--train-seed", type=int, default=None)
    p.add_argument("--valid-name", default="synlethdb_valid")
    p.add_argument("--train-seconds", type=float, default=None)
    p.add_argument("--params", default=None, help="JSON object overriding model parameters")
    return p.parse_args(argv)


def find(root, name):
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    if not hits:
        raise SystemExit("ERROR: %s not found under %s" % (name, root))
    return sorted(hits, key=len)[0]


def link(src, dst):
    if not os.path.isdir(os.path.dirname(dst)):
        os.makedirs(os.path.dirname(dst))
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def locate(root, name):
    local = os.path.join(BUNDLE, "data_small", name)
    if os.path.exists(local):
        return local
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    return sorted(hits, key=len)[0] if hits else None


def setup(args):
    repo = os.path.join(args.work, "SL_benchmark")
    if os.path.isdir(repo):
        shutil.rmtree(repo)
    shutil.copytree(os.path.join(BUNDLE, "SL_benchmark", "src"),
                    os.path.join(repo, "src"), copy_function=shutil.copyfile)
    for root, dirs, _ in os.walk(repo):
        for d in [root] + [os.path.join(root, x) for x in dirs]:
            os.chmod(d, 0o755)
    pre = os.path.join(repo, "data", "preprocessed_data")
    for name, rel in SMALL.items():
        link(os.path.join(BUNDLE, "data_small", name), os.path.join(pre, rel))
    for table in (LARGE, OPTIONAL):
        for name, rel in table.items():
            src = locate(args.input_root, name)
            if src is None:
                print("note: %s not found; models that need it will fail" % name)
                continue
            link(src, os.path.join(pre, rel))
    os.makedirs(os.path.join(repo, "data", "data_split"))
    os.makedirs(os.path.join(pre, "gcatsl_data"), exist_ok=True)
    os.makedirs(os.path.join(pre, "ptgnn_data"), exist_ok=True)
    return repo


def tf1_legacy():
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    import tensorflow as tf
    v1 = tf.compat.v1
    v1.disable_v2_behavior()
    def soft(base):
        class Soft(base):
            def __init__(self, target="", graph=None, config=None):
                config = config or v1.ConfigProto()
                config.allow_soft_placement = True
                config.gpu_options.allow_growth = True
                super(Soft, self).__init__(target, graph, config)
        return Soft

    for mod in {id(m): m for m in (v1, v1.compat.v1, tf.compat.v1)}.values():
        if not getattr(mod.Session, "_slxval_soft", False):
            mod.Session = soft(mod.Session)
            mod.Session._slxval_soft = True
        if not getattr(mod.InteractiveSession, "_slxval_soft", False):
            mod.InteractiveSession = soft(mod.InteractiveSession)
            mod.InteractiveSession._slxval_soft = True
    sys.modules["tensorflow"] = v1
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and not getattr(torch.svd, "_slxval_fallback", False):
        original = torch.svd

        def svd(a, *rest, **kw):
            try:
                return original(a, *rest, **kw)
            except RuntimeError as exc:
                if "cusolver" not in str(exc).lower():
                    raise
            print("note: cuSOLVER unavailable next to TensorFlow; torch.svd retried with MAGMA",
                  flush=True)
            try:
                torch.backends.cuda.preferred_linalg_library("magma")
                return original(a, *rest, **kw)
            except RuntimeError as exc:
                print("note: MAGMA failed (%s); torch.svd computed on the CPU" % exc, flush=True)
                out = original(a.cpu(), *rest, **kw)
                return type(out)(x.to(a.device) for x in out)

        svd._slxval_fallback = True
        torch.svd = svd
    print("TensorFlow %s through tf.compat.v1, GPUs: %s"
          % (tf.__version__, tf.config.list_physical_devices("GPU")))


def lowmem_eval_all_data(original, get_feed_dict):
    """Same pairs, order, batch size and padding as eval_all_data, without
    materialising every pair at once.  Checked against the original on a
    small node count before the full run."""

    def scores_dense(sess, model, batch_size, num_node, report=0):
        rows, cols = np.triu_indices(num_node, k=1)
        rows, cols = rows.astype(np.int32), cols.astype(np.int32)
        total = len(rows)
        padded = total + (batch_size - total % batch_size) % batch_size
        out = np.zeros((num_node, num_node), dtype=np.float32)
        zeros = np.zeros(batch_size)
        t0 = time.time()
        for b, start in enumerate(range(0, padded, batch_size)):
            idx = np.arange(start, start + batch_size)
            src = np.where(idx < total, idx, idx - total)
            data = np.c_[rows[src], cols[src], zeros]
            s = model.cal_scores(sess, get_feed_dict(model, data, 0, batch_size))
            keep = idx < total
            out[rows[idx[keep]], cols[idx[keep]]] = s[keep]
            if report and (b + 1) % report == 0:
                print("  scored %d/%d batches, %.0f s" % (
                    b + 1, padded // batch_size, time.time() - t0), flush=True)
        return out + out.T

    def wrapper(sess, model, batch_size, num_node):
        small = 300
        ref = original(sess, model, batch_size, small)
        ref = np.asarray(ref.todense() if hasattr(ref, "todense") else ref)
        mine = scores_dense(sess, model, batch_size, small)
        diff = float(np.max(np.abs(ref - mine)))
        print("low-memory scoring check on %d nodes: max |diff| = %.3g"
              % (small, diff), flush=True)
        if diff > 1e-6:
            raise SystemExit("low-memory scoring disagrees with eval_all_data")
        return scores_dense(sess, model, batch_size, num_node, report=2000)

    return wrapper


def complete_graph_gcn(encoder, num_node):
    import torch
    deg = torch.arange(1, num_node + 1, dtype=torch.float32)
    inv = deg.pow(-0.5)

    def conv(layer, h):
        h = layer.lin(h)
        out = inv[:, None] * torch.cumsum(inv[:, None] * h, dim=0)
        if layer.bias is not None:
            out = out + layer.bias
        return out

    h = conv(encoder.conv1, torch.ones(num_node, encoder.conv1.in_channels)).relu()
    return conv(encoder.conv2, h)


def lowmem_get_all_score_mat(original):
    import torch
    import torch.nn.functional as F

    @torch.no_grad()
    def dense(model, num_node, sl, ppi, rea, cor, go_f, go_c, go_p, kegg,
              chunk=1000000):
        model.eval()
        if not torch.all(sl.x == 1):
            raise SystemExit("low-memory MGE4SL scoring assumes unit node features")
        x = sl.x
        embs = [complete_graph_gcn(model.encode_sl, num_node)]
        for enc, g in ((model.encode_ppi, ppi), (model.encode_reactome, rea),
                       (model.encode_corum, cor), (model.encode_go_f, go_f),
                       (model.encode_go_c, go_c), (model.encode_go_p, go_p),
                       (model.encode_kegg, kegg)):
            embs.append(enc(x, g.train_pos_edge_index))
        rows, cols = np.triu_indices(num_node, k=1)
        rows = torch.from_numpy(rows.astype(np.int64))
        cols = torch.from_numpy(cols.astype(np.int64))
        out = np.zeros((num_node, num_node), dtype=np.float32)
        for start in range(0, len(rows), chunk):
            a, b = rows[start:start + chunk], cols[start:start + chunk]
            feat = torch.cat([z[a] + z[b] for z in embs], dim=1)
            h = F.relu(model.linear1(feat))
            h = F.relu(model.linear2(h))
            pred = torch.sigmoid(model.linear3(h).squeeze(1))
            out[a.numpy(), b.numpy()] = pred.numpy()
        return out + out.T

    def wrapper(model, num_node, *graphs):
        small = 300
        ref = np.asarray(original(model, small, *graphs))
        mine = dense(model, small, *graphs)
        diff = float(np.max(np.abs(ref - mine)))
        print("low-memory MGE4SL scoring check on %d nodes: max |diff| = %.3g"
              % (small, diff), flush=True)
        if diff > 1e-5:
            raise SystemExit("low-memory MGE4SL scoring disagrees with original")
        t = time.time()
        res = dense(model, num_node, *graphs)
        print("  full score matrix in %.0f s" % (time.time() - t), flush=True)
        return res

    return wrapper


def pairs(arr):
    return [(int(a), int(b)) for a, b in np.asarray(arr).reshape(-1, 2)]


def subsample(rng, arr, n):
    arr = np.asarray(arr).reshape(-1, 2)
    if n >= len(arr):
        return arr
    return arr[np.sort(rng.choice(len(arr), size=n, replace=False))]


def reseed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    if "torch" in sys.modules:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if "tensorflow" in sys.modules:
        import tensorflow as tf
        tf.compat.v1.set_random_seed(seed)
    print("training seed set to %d" % seed)


def memory_monitor(every=None):
    every = every or int(os.environ.get("SLXVAL_MEMORY_EVERY", "300"))
    import threading

    def read(path, key):
        try:
            for line in open(path):
                if line.startswith(key):
                    return int(line.split()[1]) // 1024
        except OSError:
            return -1
        return -1

    def loop():
        while True:
            time.sleep(every)
            print("memory: process %d MB, available %d MB"
                  % (read("/proc/self/status", "VmRSS"), read("/proc/meminfo", "MemAvailable")),
                  flush=True)

    threading.Thread(target=loop, daemon=True).start()


def run_trainer(args, trainer, params, pos_samples, neg_samples, captured):
    if args.train_seed is not None:
        reseed(args.train_seed)
    print("training %s ..." % args.model)
    memory_monitor()
    t1 = time.time()
    try:
        trainer(params, pos_samples, neg_samples, None, False, None, True)
    except Exception as exc:
        if captured["score"] is None:
            raise
        print("WARNING: trainer raised after scoring (%s: %s); continuing "
              "with the captured score matrix" % (type(exc).__name__, exc),
              flush=True)
    train_seconds = time.time() - t1
    print("training finished in %.1f s" % train_seconds)
    return train_seconds


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, HERE)
    from slxval import external as ext
    from run_cpu_model import install_wandb_stub

    t0 = time.time()
    repo = setup(args)
    print("layout ready in %.1f s" % (time.time() - t0))

    eval_dir = args.eval_dir or os.path.join(HERE, "out", "eval")
    train = np.load(os.path.join(eval_dir, "train.npz"))
    pos_samples, neg_samples = ext.build_indep_pickle(
        train_pos=pairs(train["train_pos"]), train_neg=pairs(train["train_neg"]),
        eval_pos=pairs(train["valid_pos"]), eval_neg=pairs(train["valid_neg"]),
        num_node=9845, kfold=1)
    for samples in (pos_samples, neg_samples):
        samples[1] = [g.copy() for g in samples[2]]
        samples[4] = [a.copy() for a in samples[5]]
    cell = "k562_kaggle"
    ext.write_indep_pickle(
        os.path.join(repo, "data", "data_split", "CV1_1_cell_%s.pkl" % cell),
        pos_samples, neg_samples)

    install_wandb_stub()
    src = os.path.join(repo, "src")
    os.chdir(src)
    sys.path.insert(0, src)
    import preprocess
    from config import get_config_dict

    pos_samples, neg_samples = preprocess.get_kfold_data_pos_neg(
        5, 9845, 0.8, 0, 0.2, 1, 1.0, "CV1", "Random", None, True, cell)

    if args.model in TF1_LEGACY:
        tf1_legacy()
    if args.model in TF1_GRAPH:
        import tensorflow as tf
        tf.compat.v1.disable_eager_execution()
        print("TensorFlow %s, graph mode, GPUs: %s"
              % (tf.__version__, tf.config.list_physical_devices("GPU")))
    if args.model == "SLGNN":
        for name in ("dgl", "torch_scatter"):
            try:
                importlib.import_module(name)
                if name == "dgl":
                    importlib.import_module("dgl.nn").GATConv
            except Exception:
                sys.path.insert(0, os.path.join(HERE, "compat"))
                for key in [k for k in sys.modules if k.split(".")[0] == name]:
                    del sys.modules[key]
                print("using compat %s" % name)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    module = importlib.import_module(TRAINERS[args.model])
    if visible is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible
    if hasattr(module, "cuda_device") and args.model not in TF1_LEGACY:
        import torch
        if torch.cuda.is_available():
            print("GPU: %s" % torch.cuda.get_device_name(0))
        else:
            print("WARNING: no GPU visible; running %s on CPU" % args.model)
            for name, mod in list(sys.modules.items()):
                if name.split(".")[0] in ("models", "utils", "train") and \
                        hasattr(mod, "cuda_device"):
                    mod.cuda_device = torch.device("cpu")
            for name, mod in list(sys.modules.items()):
                if name.split(".")[0] in ("models", "utils", "train") and \
                        getattr(mod, "device", None) == "cuda:0":
                    mod.device = "cpu"

    valid_obj = pos_samples[4][0]
    captured = {"best": -np.inf, "score": None, "last": None, "valid_calls": 0}
    original = module.cal_metrics

    def capture(score_mat, pos_index, neg_index, seen_index=None):
        m = original(score_mat, pos_index, neg_index, seen_index)
        captured["last"] = score_mat
        if pos_index is valid_obj:
            captured["valid_calls"] += 1
            if m[1] > captured["best"]:
                captured["best"] = m[1]
                captured["score"] = np.array(score_mat, copy=True)
                os.makedirs(os.path.join(args.work, "out"), exist_ok=True)
                np.save(os.path.join(args.work, "out", "scores_%s.partial.npy"
                                     % args.model.lower()),
                        np.asarray(captured["score"], dtype=np.float32))
        return m

    module.cal_metrics = capture
    if args.model == "SLGNN":
        sys.path.append(os.path.join(HERE, "compat"))
        import slgnn_lowmem
        import models.slgnn as slgnn_model
        slgnn_model.Aggregator.forward = slgnn_lowmem.aggregator_forward
        os.makedirs(os.path.join(args.work, "out"), exist_ok=True)
        module.final_test = slgnn_lowmem.final_test_wrapper(
            module.final_test, os.path.join(args.work, "out", "slgnn_parts"),
            os.path.join(args.work, "out", "slgnn_model.pt"))
    if hasattr(module, "eval_all_data"):
        module.eval_all_data = lowmem_eval_all_data(module.eval_all_data,
                                                    module.get_feed_dict)
    if hasattr(module, "get_all_score_mat"):
        module.get_all_score_mat = lowmem_get_all_score_mat(
            module.get_all_score_mat)
    params = get_config_dict(args.model, 9845, 1.0, "CV1", "Random")
    for key in ("kfold", "KFold"):
        if key in params:
            params[key] = 1
    if args.params:
        override = json.loads(args.params)
        unknown = sorted(set(override) - set(params))
        if unknown:
            raise SystemExit("unknown parameters for %s: %s" % (args.model, ", ".join(unknown)))
        params.update(override)
        print("parameter overrides: %s" % json.dumps(override, sort_keys=True))
    if args.setup_only:
        print("setup-only: pickle %d/%d elements, trainer %s, folds forced to 1"
              % (len(pos_samples), len(neg_samples), module.__name__))
        return 0
    trainer = getattr(module, "train_" + args.model.lower())

    if args.scores_from:
        print("skipping training; scores from %s" % args.scores_from)
        captured["score"] = np.load(args.scores_from)
        train_seconds = args.train_seconds
    else:
        train_seconds = run_trainer(args, trainer, params, pos_samples,
                                    neg_samples, captured)
    chosen = captured["score"] if captured["score"] is not None else captured["last"]
    score = np.asarray(chosen, dtype=np.float64)
    if not args.scores_from:
        print("score matrix taken at best validation F1 (%.4f) over %d evaluations"
              % (captured["best"], captured["valid_calls"]))
    out = os.path.join(args.work, "out")
    if not os.path.isdir(out):
        os.makedirs(out)
    if not args.no_save_scores and not args.scores_from:
        np.save(os.path.join(out, "scores_%s.npy" % args.model.lower()),
                score.astype(np.float32))

    seen = np.asarray(train["train_pos"]).reshape(-1, 2)
    rows = []
    t2 = time.time()
    vp = np.asarray(train["valid_pos"]).reshape(-1, 2)
    vn = np.asarray(train["valid_neg"]).reshape(-1, 2)
    m = preprocess.cal_metrics(score, vp, vn, seen)
    row = {"model": args.model, "stratum": args.valid_name,
           "variant": "holdout_1to1", "n_pos": int(len(vp)),
           "n_neg": int(len(vn))}
    row.update({k: float(v) for k, v in zip(METRICS, m)})
    rows.append(row)
    print("%-22s %-14s pos %5d neg %6d  AUROC %.4f  AUPR %.4f  NDCG10 %.4f"
          % (args.valid_name, "holdout_1to1", len(vp), len(vn),
             row["AUROC"], row["AUPR"], row["NDCG10"]))
    names = sorted(os.path.splitext(os.path.basename(f))[0]
                   for f in glob.glob(os.path.join(eval_dir, "*.npz"))
                   if not f.endswith("train.npz"))
    names = [n for n in PRIMARY if n in names] + [n for n in names
                                                  if n not in PRIMARY]
    for name in names:
        e = np.load(os.path.join(eval_dir, name + ".npz"))
        pos = np.asarray(e["eval_pos"]).reshape(-1, 2)
        neg = np.asarray(e["eval_neg"]).reshape(-1, 2)
        conf = np.asarray(e["eval_neg_conflict"]).reshape(-1, 2)
        leak = np.asarray(e["eval_pos_leaked"]).reshape(-1, 2)
        both = np.vstack([neg, conf]) if len(conf) else neg
        variants = []
        if len(pos) >= args.min_pos and len(neg):
            rng = np.random.RandomState(args.seed)
            variants += [
                ("clean_1to1", pos, subsample(rng, neg, len(pos)), seen),
                ("clean_all", pos, neg, seen),
                ("conflict_1to1", pos, subsample(rng, both, len(pos)), seen),
                ("conflict_all", pos, both, seen),
            ]
            if len(conf) >= args.min_pos:
                variants.append(("conflict_only", pos, conf, seen))
        if len(leak) >= args.min_pos and len(neg):
            rng = np.random.RandomState(args.seed)
            variants.append(("leaked_1to1", leak, subsample(rng, neg, len(leak)),
                             None))
        for label, p, n, s in variants:
            m = preprocess.cal_metrics(score, p, n, s)
            row = {"model": args.model, "stratum": name, "variant": label,
                   "n_pos": int(len(p)), "n_neg": int(len(n))}
            row.update({k: float(v) for k, v in zip(METRICS, m)})
            rows.append(row)
            print("%-22s %-14s pos %5d neg %6d  AUROC %.4f  AUPR %.4f  "
                  "NDCG10 %.4f" % (name, label, len(p), len(n), row["AUROC"],
                                   row["AUPR"], row["NDCG10"]))
    eval_seconds = time.time() - t2

    tsv = os.path.join(out, "results_%s.tsv" % args.model.lower())
    cols = ["model", "stratum", "variant", "n_pos", "n_neg"] + METRICS
    with open(tsv, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) if not isinstance(r[c], float)
                               else "%.6f" % r[c] for c in cols) + "\n")

    info = {
        "model": args.model,
        "train_seconds": None if train_seconds is None else round(train_seconds, 1),
        "scores_from": args.scores_from,
        "train_seed": args.train_seed,
        "params": json.loads(args.params) if args.params else None,
        "eval_seconds": round(eval_seconds, 1),
        "total_seconds": round(time.time() - t0, 1),
        "dtype": "float64", "python": platform.python_version(),
        "numpy": np.__version__, "cpu_count": os.cpu_count(),
        "n_rows": len(rows),
    }
    try:
        import scipy
        import sklearn
        info.update(scipy=scipy.__version__, sklearn=sklearn.__version__)
    except ImportError:
        pass
    with open(os.path.join(out, "run_info_%s.json" % args.model.lower()),
              "w") as fh:
        json.dump(info, fh, indent=2)
    print()
    print(json.dumps(info, indent=2))
    print(tsv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
