#!/usr/bin/env python
"""Run one CPU-only SL_benchmark model against an external evaluation set.

SL2MF and GRSMF are pure numpy; ``main.py`` is bypassed only because it imports
torch and tensorflow at module scope for models we are not running here. The
training and metric code called below is the published code, unmodified.
"""

from __future__ import absolute_import, division, print_function

import argparse
import os
import sys
import time
import types

import numpy as np

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

CPU_MODELS = {"SL2MF": "train.train_sl2mf", "GRSMF": "train.train_grsmf"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True, help="SL_benchmark checkout root")
    p.add_argument("--model", required=True, choices=sorted(CPU_MODELS))
    p.add_argument("--cell-line", required=True)
    p.add_argument("--xtimes", type=int, default=1)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--dtype", default="auto", choices=["auto", "float32",
                                                       "float64"])
    p.add_argument("--kfold", type=int, default=1,
                   help="folds to run; every fold of an external-test pickle "
                        "holds the same training data, so one is enough")
    return p.parse_args(argv)


class _Silent(object):
    def __call__(self, *a, **k):
        return self

    def __getattr__(self, name):
        return self

    def __setattr__(self, name, value):
        pass

    def __getitem__(self, key):
        return self

    def __setitem__(self, key, value):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(())

    def __bool__(self):
        return False


def install_wandb_stub():
    if "wandb" in sys.modules:
        return False
    try:
        import wandb  # noqa: F401
        return False
    except ImportError:
        pass
    silent = _Silent()
    stub = types.ModuleType("wandb")
    stub.__file__ = os.path.abspath(__file__)
    for name in ("init", "log", "finish", "watch", "save", "define_metric",
                 "Table", "Image", "Histogram", "config", "run", "summary"):
        setattr(stub, name, silent)
    sys.modules["wandb"] = stub
    return True


def choose_dtype(requested):
    if requested != "auto":
        return np.dtype(requested)
    try:
        import resource  # noqa: F401
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    gb = int(line.split()[1]) / 1048576.0
                    return np.float64 if gb >= 12 else np.float32
    except Exception:
        pass
    try:
        import subprocess
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"])
        gb = int(out.strip()) / 1073741824.0
        return np.float64 if gb >= 16 else np.float32
    except Exception:
        return np.float32


def patch_loads(dtype):
    """Make np.load return the requested precision for the dense matrices."""
    original = np.load

    def loader(*args, **kwargs):
        arr = original(*args, **kwargs)
        if isinstance(arr, np.ndarray) and arr.dtype == np.float64 \
                and arr.ndim == 2 and arr.shape[0] > 1000:
            return arr.astype(dtype, copy=False)
        return arr

    np.load = loader
    return original


def main(argv=None):
    args = parse_args(argv)
    src = os.path.join(os.path.abspath(args.repo), "src")
    if not os.path.isdir(src):
        print("ERROR: %s is not an SL_benchmark checkout" % args.repo,
              file=sys.stderr)
        return 2

    out_dir = os.path.abspath(args.out_dir or "out/runs")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    stubbed = install_wandb_stub()
    if stubbed:
        print("wandb is not installed; logging calls are no-ops")

    dtype = choose_dtype(args.dtype)
    print("dense feature matrices will be loaded as %s" % np.dtype(dtype).name)

    os.chdir(src)
    sys.path.insert(0, src)

    import importlib
    import preprocess
    from config import get_config_dict

    patch_loads(dtype)

    pos_samples, neg_samples = preprocess.get_kfold_data_pos_neg(
        5, 9845, 0.8, 0, 0.2, 1, 1.0, "CV1", "Random", None, True,
        args.cell_line)
    print("loaded %d-element pickle for cell line %s"
          % (len(pos_samples), args.cell_line))

    params = get_config_dict(args.model, 9845, 1.0, "CV1", "Random")
    params["kfold"] = args.kfold
    print("folds: %d" % args.kfold)
    module = importlib.import_module(CPU_MODELS[args.model])
    trainer = getattr(module, "train_" + args.model.lower())

    started = time.time()
    metrics = trainer(params, pos_samples, neg_samples, None, False, None,
                      True)
    elapsed = time.time() - started

    metrics = np.asarray(metrics)
    stem = os.path.join(out_dir, "%s_%s" % (args.model.lower(),
                                            args.cell_line))
    np.save(stem + "_metrics.npy", metrics)
    header = ["set", "AUROC", "AUPR", "F1", "NDCG10", "NDCG20", "NDCG50",
              "Recall10", "Recall20", "Recall50", "Precision10",
              "Precision20", "Precision50", "MAP10", "MAP20", "MAP50"]
    labels = ["synlethdb_valid", "external_test"]
    with open(stem + "_metrics.tsv", "w") as fh:
        fh.write("\t".join(header) + "\n")
        for label, row in zip(labels, np.atleast_2d(metrics)):
            fh.write(label + "\t" + "\t".join("%.6f" % float(v) for v in row))
            fh.write("\n")

    print()
    print("shape %s, %.1f s" % (metrics.shape, elapsed))
    print(stem + "_metrics.tsv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
