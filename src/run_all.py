#!/usr/bin/env python
"""Reproduce every result of the project from raw inputs.

Stages run in order and each step is skipped when its outputs already exist,
so an interrupted session can be restarted with the same command.

  data      evaluation sets, model-free audits, control and alternative-label sets
  cpu       train SL2MF, GRSMF, NSF4SL, KG4SL, MGE4SL on SynLethDB
  gpu       train DDGCN and SLGNN on SynLethDB
  seeds     NSF4SL and MGE4SL with training seeds 1 and 2
  control   NSF4SL and MGE4SL trained on SLKB K562 labels
  degneg    NSF4SL and MGE4SL trained with degree-matched negatives
  analysis  all statistics on the score matrices that exist
  depmap    DepMap co-expression and co-essentiality scores from the benchmark CSVs
  featmodel feature model trained with degree-matched negatives
  loso      NSF4SL trained on SLKB labels, leave one study out
  extra     consolidated meta-analysis and ceiling, cross-study agreement, CV
            baselines, gene overlap, PPI overlap, gene effects, top-k, power
  compare   compare the produced tables with the reference tables
  newmodels train CMFW, SLMGAE, PTGNN on SynLethDB (GCATSL dropped, see DROPPED_MODELS)
  gcatsl    GCATSL on a high-memory machine (outside Kaggle): main, time split, noslkb and
            source training sets; --models selects main,ts,noslkb,source
  final11   matched meta-analysis with all trained benchmark models
  hparam    NSF4SL hyperparameter grid, matched meta-analysis per setting
  mgesplits MGE4SL on four alternative training/validation splits
  timesplit SynLethDB split by publication year, models retrained
  tsmeta    matched meta-analysis of the time-split test strata
  spidr     external evaluation on the SPIDR screen (Fielden et al. 2025)
  sens      multiple testing, matching, cell line, error and in-domain analyses
  harle     external evaluation on the Harle et al. 2025 paralog screens
  noslkb    models retrained without SynLethDB pairs from SLKB studies or GEMINI
  noslkbmeta matched meta-analysis of the noslkb models on the SLKB strata
  source    models trained on computational and text-mining pairs only
  sourcemeta matched meta-analysis of the source models on experimental pairs
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.dirname(os.path.dirname(HERE))

CPU_MODELS = ["SL2MF", "GRSMF", "NSF4SL", "KG4SL", "MGE4SL"]
GPU_MODELS = ["DDGCN", "SLGNN"]
ALL_MODELS = ["SL2MF", "GRSMF", "DDGCN", "NSF4SL", "KG4SL", "MGE4SL", "SLGNN"]
SEED_MODELS = ["NSF4SL", "MGE4SL"]
SEEDS = [1, 2]
CONTROL_MODELS = ["NSF4SL", "MGE4SL"]
ALT_METHODS = ["gemini_Strong", "gemini_SensitiveLethality", "horlbeck", "mageck",
               "mageck_score_Z", "median_b", "median_b_score_Z", "median_nb",
               "median_nb_score_Z", "sgrna_b", "sgrna_nb"]
STAGES = ["data", "cpu", "gpu", "seeds", "control", "degneg", "analysis", "depmap", "featmodel",
          "loso", "extra", "compare"]
NEW_MODELS = ["CMFW", "SLMGAE", "PTGNN"]
DROPPED_MODELS = {"GCATSL": "runs out of memory on Kaggle (process above 21 GB after one epoch)"}
GCATSL_TAGS = {"main": "COLAB", "ts": "COLAB_TS2015", "noslkb": "COLAB_NOSLKB",
               "source": "COLAB_SOURCE"}


def gcatsl_score(P, kind):
    path = score_path(P, "GCATSL", GCATSL_TAGS[kind])
    return ["GCATSL=%s" % path] if os.path.exists(path) else []
TS_MODELS = ["SL2MF", "GRSMF", "NSF4SL", "KG4SL", "MGE4SL", "DDGCN", "SLGNN"] + NEW_MODELS
TS_CUTOFF = 2015
MGE_SPLIT_SEEDS = [11, 12, 13, 14]
HPARAM_GRID = [("latent64", {"latent_size": 64}), ("latent1024", {"latent_size": 1024}),
               ("lr1e-4", {"lr": 0.0001}), ("lr1e-2", {"lr": 0.01}),
               ("wd0", {"weight_decay": 0.0}), ("wd5e-3", {"weight_decay": 0.005}),
               ("aug0.3", {"aug_ratio": 0.3}), ("long", {"epochs": 300, "early_stop": 20})]
E_STAGES = ["newmodels", "hparam", "mgesplits", "timesplit", "tsmeta", "final11", "spidr", "sens",
            "harle", "noslkb", "noslkbmeta", "source", "sourcemeta"]
IMPORT_DIRS = ["work", "depmap", "featmodel", "analysis", "analysis_extra", "eval", "eval_degneg",
               "eval_ts%d" % TS_CUTOFF, "eval_noslkb", "eval_source",
               "analysis_e", "eval_spidr", "eval_spidr_mis", "eval_harle", "eval_harle_noslkb"]
DEGNEG_MODELS = ["NSF4SL", "MGE4SL"]
LEAK_STUDIES = "30033366,26864203"
DEPMAP_FILES = {"expression": "DepMap_Expression_corr.csv", "effect": "DepMap_Effect_corr.csv"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stages", default=",".join(STAGES))
    p.add_argument("--out", default=None)
    p.add_argument("--input-root", default="/kaggle/input")
    p.add_argument("--import-root", default=None)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--alt-boot", type=int, default=300)
    p.add_argument("--models", default=None)
    p.add_argument("--hours", type=float, default=None,
                   help="stop starting or running steps after this many hours "
                        "(default 11.25 on Kaggle, unlimited elsewhere)")
    p.add_argument("--reuse-scores", default=None)
    p.add_argument("--skip", default=None,
                   help="comma-separated step names to skip, e.g. in_domain,in_domain_spidr")
    return p.parse_args(argv)


class Runner(object):
    def __init__(self, out, hours=None, skip=None):
        self.out = out
        self.skip = set(x.strip() for x in skip.split(",")) if skip else set()
        self.deadline = time.time() + hours * 3600 if hours else None
        self.stopped = False
        self.logs = os.path.join(out, "logs")
        os.makedirs(self.logs, exist_ok=True)
        self.journal = os.path.join(out, "steps.tsv")

    def step(self, name, cmd, outputs, cwd=HERE):
        if name in self.skip:
            print("skip  %-34s (named in --skip)" % name, flush=True)
            return False
        if outputs and all(os.path.exists(o) for o in outputs):
            print("skip  %-34s (outputs exist)" % name, flush=True)
            return True
        if self.deadline and time.time() >= self.deadline:
            if not self.stopped:
                print("stop  time budget used; remaining steps run in the next session",
                      flush=True)
            self.stopped = True
            return False
        log = os.path.join(self.logs, name + ".log")
        print("run   %-34s" % name, flush=True)
        t = time.time()
        with open(log, "w") as fh:
            proc = subprocess.Popen([sys.executable, "-u", "-W", "ignore"] + cmd,
                                    stdout=fh, stderr=subprocess.STDOUT, cwd=cwd,
                                    env=dict(os.environ, WANDB_MODE="disabled"))
            try:
                code = proc.wait(timeout=None if not self.deadline
                                 else max(1, self.deadline - time.time()))
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                code = -9
                self.stopped = True
                fh.write("\nstopped by run_all.py time budget\n")
        dt = time.time() - t
        ok = code == 0 and all(os.path.exists(o) for o in outputs)
        print("%s  %-34s %.0f s  log %s" % ("done" if ok else "FAIL", name, dt, log),
              flush=True)
        if not ok and os.path.exists(log):
            tail = open(log, errors="replace").read().splitlines()[-15:]
            print("\n".join("      | " + line for line in tail), flush=True)
        with open(self.journal, "a") as fh:
            fh.write("%s\t%s\t%d\t%.1f\n" % (time.strftime("%Y-%m-%d %H:%M:%S"),
                                             name, code, dt))
        return ok


def paths(args):
    out = args.out or ("/kaggle/working/repro" if os.path.isdir("/kaggle/working")
                       else os.path.join(os.getcwd(), "repro_out"))
    raw = os.path.join(BUNDLE, "data_raw")
    small = os.path.join(BUNDLE, "data_small")
    return {
        "out": out,
        "eval": os.path.join(out, "eval"),
        "ctrl_eval": os.path.join(out, "eval_ctrl_k562"),
        "degneg_eval": os.path.join(out, "eval_degneg"),
        "alt": os.path.join(out, "alt_labels"),
        "modelfree": os.path.join(out, "modelfree"),
        "work": os.path.join(out, "work"),
        "analysis": os.path.join(out, "analysis"),
        "extra": os.path.join(out, "analysis_extra"),
        "depmap": os.path.join(out, "depmap"),
        "featmodel": os.path.join(out, "featmodel", "scores_featmodel_dn.npy"),
        "loso": os.path.join(out, "loso_sets"),
        "ppi": os.path.join(small, "ppi_sparse_upper_matrix_without_sl_relation_9845.npz"),
        "kg": os.path.join(small, "fin_kg_wo_sl_9845.csv"),
        "meta_table": os.path.join(small, "meta_table_9845.csv"),
        "train_labels": os.path.join(small, "human_sl_9845.csv"),
        "original": os.path.join(raw, "SLKB_original_scores.csv"),
        "calculated": os.path.join(raw, "SLKB_calculated_scores.csv"),
        "hgnc": os.path.join(raw, "hgnc_complete_set.txt"),
        "entities": os.path.join(raw, "fin_entities.csv"),
        "reference": os.path.join(BUNDLE, "reference"),
        "e": os.path.join(out, "analysis_e"),
        "spidr_table": os.path.join(raw, "spidr_table3_40205037.csv"),
        "synlethdb": os.path.join(raw, "synlethdb_human_sl_detailed.tsv"),
        "pmid_years": os.path.join(raw, "synlethdb_pmid_years.tsv"),
        "ts_eval": os.path.join(out, "eval_ts%d" % TS_CUTOFF),
        "spidr_eval": os.path.join(out, "eval_spidr"),
        "spidr_mis_eval": os.path.join(out, "eval_spidr_mis"),
        "spidr_table4": os.path.join(raw, "spidr_table4_40205037.xlsx"),
        "harle_table": os.path.join(raw, "harle2025_additional_file1.xlsx"),
        "harle_eval": os.path.join(out, "eval_harle"),
        "noslkb_eval": os.path.join(out, "eval_noslkb"),
        "source_eval": os.path.join(out, "eval_source"),
    }


def score_path(P, model, tag=None):
    d = model if tag is None else "%s_%s" % (model, tag)
    return os.path.join(P["work"], d, "out", "scores_%s.npy" % model.lower())


def import_previous(P, root):
    if not root or not os.path.isdir(root):
        return
    n = 0
    hits = []
    for d in IMPORT_DIRS:
        hits += glob.glob(os.path.join(root, "**", "repro", d, "**", "*"), recursive=True)
    for f in hits:
        if not os.path.isfile(f):
            continue
        rel = f.split(os.sep + "repro" + os.sep, 1)[1]
        dst = os.path.join(P["out"], rel)
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.symlink(f, dst)
        n += 1
    print("imported %d files from %s" % (n, root))


def reuse_scores(P, root):
    for m in ALL_MODELS:
        src = os.path.join(root, "scores_%s.npy" % m.lower())
        dst = score_path(P, m)
        if os.path.exists(src) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(src, dst)
            print("reusing %s" % src)


def stage_data(R, P):
    common = ["--meta-table", P["meta_table"], "--train-labels", P["train_labels"]]
    R.step("build_eval_sets",
           ["build_eval_sets.py"] + common + ["--entities", P["entities"],
            "--hgnc", P["hgnc"], "--slkb-scores", P["original"], "--out-dir", P["eval"]],
           [os.path.join(P["eval"], "train.npz"), os.path.join(P["eval"], "manifest.json")])
    R.step("audit_by_stratum",
           ["audit_by_stratum.py"] + common + ["--slkb-scores", P["original"],
            "--entities", P["entities"], "--hgnc", P["hgnc"], "--out-dir", P["modelfree"]],
           [os.path.join(P["modelfree"], "audit_by_stratum.tsv")])
    R.step("audit_by_cellline",
           ["audit_by_cellline.py"] + common + ["--slkb-scores", P["original"],
            "--out-dir", P["modelfree"]],
           [os.path.join(P["modelfree"], "audit_by_cellline.tsv")])
    R.step("label_sensitivity",
           ["label_sensitivity.py", "--original", P["original"], "--calculated",
            P["calculated"], "--out-dir", P["modelfree"]],
           [os.path.join(P["modelfree"], "label_sensitivity_strata.tsv")])
    R.step("build_control_sets",
           ["build_slkb_control.py", "--eval-dir", P["eval"], "--out-dir", P["ctrl_eval"],
            "--also-exclude", os.path.join(P["eval"], "train.npz")],
           [os.path.join(P["ctrl_eval"], "train.npz"),
            os.path.join(P["ctrl_eval"], "k562_heldout.npz")])
    R.step("build_degree_negatives",
           ["build_degree_negatives.py", "--eval-dir", P["eval"], "--out-dir", P["degneg_eval"]],
           [os.path.join(P["degneg_eval"], "train.npz")])
    R.step("build_alt_label_sets",
           ["build_alt_label_sets.py", "--eval-dir", P["eval"], "--original", P["original"],
            "--calculated", P["calculated"], "--meta-table", P["meta_table"],
            "--entities", P["entities"], "--hgnc", P["hgnc"], "--out-dir", P["alt"]],
           [os.path.join(P["alt"], "alt_label_manifest.json")])


def train(R, P, args, model, tag=None, eval_dir=None, extra=()):
    d = model if tag is None else "%s_%s" % (model, tag)
    work = os.path.join(P["work"], d)
    out_scores = score_path(P, model, tag)
    results = os.path.join(work, "out", "results_%s.tsv" % model.lower())
    cmd = ["kaggle_run.py", "--model", model, "--input-root", args.input_root,
           "--work", work, "--eval-dir", eval_dir or P["eval"]] + list(extra)
    if model == "SLGNN" and not os.path.exists(out_scores):
        pt = os.path.join(work, "out", "slgnn_model.pt")
        if os.path.exists(pt):
            if R.step("resume_" + d, ["slgnn_resume.py", "--work", work], [out_scores]):
                cmd += ["--scores-from", out_scores]
    elif os.path.exists(out_scores) and not os.path.exists(results):
        cmd += ["--scores-from", out_scores]
    return R.step("train_" + d, cmd, [out_scores, results])


def available(P, models):
    return [m for m in models if os.path.exists(score_path(P, m))]


def stage_analysis(R, P, args):
    A = P["analysis"]
    os.makedirs(A, exist_ok=True)
    have = available(P, ALL_MODELS)
    print("models with score matrices: %s" % ", ".join(have))
    deg = os.path.join(A, "scores_degree.npy")
    R.step("degree_baseline",
           ["degree_baseline.py", "--eval-dir", P["eval"], "--out", deg, "--models"]
           + ["%s=%s" % (m, score_path(P, m)) for m in have],
           [deg])
    boot = str(args.boot)
    for m in have + ["DEG"]:
        sp = deg if m == "DEG" else score_path(P, m)
        name = "degree" if m == "DEG" else m.lower()
        R.step("ci_" + name,
               ["analyze_scores.py", "--scores", sp, "--eval-dir", P["eval"],
                "--model", "DEGREE" if m == "DEG" else m,
                "--boot", boot, "--out", os.path.join(A, "ci_%s.tsv" % name)],
               [os.path.join(A, "ci_%s.tsv" % name)])
    scores = ["DEG=%s" % deg] + ["%s=%s" % (m, score_path(P, m)) for m in have]
    R.step("matched_eval", ["matched_eval.py", "--eval-dir", P["eval"], "--scores"] + scores
           + ["--bins", "20", "--boot", boot, "--out", os.path.join(A, "matched_eval.tsv")],
           [os.path.join(A, "matched_eval.tsv")])
    R.step("gene_bootstrap", ["gene_bootstrap.py", "--eval-dir", P["eval"], "--scores"]
           + scores + ["--boot", boot, "--out", os.path.join(A, "gene_bootstrap.tsv")],
           [os.path.join(A, "gene_bootstrap.tsv")])
    R.step("study_meta", ["study_meta.py", "--eval-dir", P["eval"], "--scores"] + scores
           + ["--boot", boot, "--out-study", os.path.join(A, "study_level.tsv"),
              "--out-meta", os.path.join(A, "meta_analysis.tsv")],
           [os.path.join(A, "meta_analysis.tsv")])

    pe = os.path.join(A, "paralog_eval")
    R.step("paralog_check", ["paralog_check.py", "--eval-dir", P["eval"], "--out-dir", pe,
                             "--scores"] + scores, [os.path.join(pe, "para_ge6.npz")])
    R.step("paralog_gene_bootstrap", ["gene_bootstrap.py", "--eval-dir", pe, "--scores"]
           + scores + ["--boot", boot, "--only", "para_ge1,para_ge3,para_ge6",
                       "--out", os.path.join(A, "paralog_gene_bootstrap.tsv")],
           [os.path.join(A, "paralog_gene_bootstrap.tsv")])

    seed_scores = ["DEG=%s" % deg]
    for m in SEED_MODELS:
        if os.path.exists(score_path(P, m)):
            seed_scores.append("%s_s456=%s" % (m, score_path(P, m)))
        for s in SEEDS:
            sp = score_path(P, m, "s%d" % s)
            if os.path.exists(sp):
                seed_scores.append("%s_s%d=%s" % (m, s, sp))
    if len(seed_scores) > 1:
        R.step("seed_gene_bootstrap", ["gene_bootstrap.py", "--eval-dir", P["eval"],
                                       "--scores"] + seed_scores
               + ["--boot", boot, "--only",
                  "synlethdb_valid,k562_30033366,jurkat_30033366,22rv1_36060092",
                  "--out", os.path.join(A, "seed_gene_bootstrap.tsv")],
               [os.path.join(A, "seed_gene_bootstrap.tsv")])
        R.step("seed_study_meta", ["study_meta.py", "--eval-dir", P["eval"], "--scores"]
               + seed_scores + ["--boot", boot,
                                "--out-study", os.path.join(A, "seed_study_level.tsv"),
                                "--out-meta", os.path.join(A, "seed_meta_analysis.tsv")],
               [os.path.join(A, "seed_meta_analysis.tsv")])

    ctrl_deg = os.path.join(A, "scores_degree_k562.npy")
    ctrl_have = [m for m in CONTROL_MODELS if os.path.exists(score_path(P, m, "ctrl"))]
    if ctrl_have:
        R.step("control_degree", ["degree_baseline.py", "--eval-dir", P["ctrl_eval"],
                                  "--out", ctrl_deg], [ctrl_deg])
        q = ["DEG_K562=%s" % ctrl_deg] + ["%s_K562=%s" % (m, score_path(P, m, "ctrl"))
                                          for m in ctrl_have]
        s = ["DEG_SYN=%s" % deg] + ["%s_SYN=%s" % (m, score_path(P, m))
                                    for m in ctrl_have if os.path.exists(score_path(P, m))]
        R.step("control_bootstrap_k562deg",
               ["gene_bootstrap.py", "--eval-dir", P["ctrl_eval"], "--scores"] + q + s
               + ["--baseline", "DEG_K562", "--boot", boot, "--only",
                  "synlethdb_valid,k562_heldout,jurkat_30033366",
                  "--out", os.path.join(A, "control_gene_bootstrap_k562deg.tsv")],
               [os.path.join(A, "control_gene_bootstrap_k562deg.tsv")])
        syndir = os.path.join(A, "eval_ctrl_syndeg")
        os.makedirs(syndir, exist_ok=True)
        for f in ("k562_heldout.npz", "jurkat_30033366.npz"):
            shutil.copy(os.path.join(P["ctrl_eval"], f), syndir)
        shutil.copy(os.path.join(P["eval"], "train.npz"), syndir)
        R.step("control_bootstrap_syndeg",
               ["gene_bootstrap.py", "--eval-dir", syndir, "--scores"] + s + q
               + ["--baseline", "DEG_SYN", "--boot", boot, "--only",
                  "k562_heldout,jurkat_30033366",
                  "--out", os.path.join(A, "control_gene_bootstrap_syndeg.tsv")],
               [os.path.join(A, "control_gene_bootstrap_syndeg.tsv")])

    ceiling = scores + ["%s_DN=%s" % (m, score_path(P, m, "DN")) for m in DEGNEG_MODELS
                        if os.path.exists(score_path(P, m, "DN"))]
    R.step("replicate_ceiling",
           ["replicate_ceiling.py", "--eval-dir", P["eval"], "--original", P["original"],
            "--meta-table", P["meta_table"], "--entities", P["entities"], "--hgnc", P["hgnc"],
            "--scores"] + ceiling + ["--boot", boot,
                                     "--out-stratum", os.path.join(A, "ceiling_strata.tsv"),
                                     "--out-study", os.path.join(A, "ceiling_study.tsv"),
                                     "--out-meta", os.path.join(A, "ceiling_meta.tsv")],
           [os.path.join(A, "ceiling_meta.tsv")])

    dn = [m for m in DEGNEG_MODELS if os.path.exists(score_path(P, m, "DN"))]
    if dn:
        sel = ["DEG=%s" % deg]
        for m in ["NSF4SL", "MGE4SL"]:
            if os.path.exists(score_path(P, m)):
                sel.append("%s=%s" % (m, score_path(P, m)))
        sel += ["%s_DN=%s" % (m, score_path(P, m, "DN")) for m in dn]
        for m in ["KG4SL", "SLGNN"]:
            if os.path.exists(score_path(P, m)):
                sel.append("%s=%s" % (m, score_path(P, m)))
        R.step("degneg_valid_gene_bootstrap",
               ["gene_bootstrap.py", "--eval-dir", P["degneg_eval"], "--scores"] + sel
               + ["--boot", boot, "--only", "synlethdb_valid",
                  "--out", os.path.join(A, "degneg_valid_gene_bootstrap.tsv")],
               [os.path.join(A, "degneg_valid_gene_bootstrap.tsv")])
        R.step("degneg_gene_bootstrap",
               ["gene_bootstrap.py", "--eval-dir", P["eval"], "--scores"] + sel
               + ["--boot", boot, "--only",
                  "synlethdb_valid,k562_30033366,jurkat_30033366,22rv1_36060092",
                  "--out", os.path.join(A, "degneg_gene_bootstrap.tsv")],
               [os.path.join(A, "degneg_gene_bootstrap.tsv")])
        R.step("degneg_study_meta",
               ["study_meta.py", "--eval-dir", P["eval"], "--scores"] + sel
               + ["--boot", boot, "--out-study", os.path.join(A, "degneg_study_level.tsv"),
                  "--out-meta", os.path.join(A, "degneg_meta_analysis.tsv")],
               [os.path.join(A, "degneg_meta_analysis.tsv")])

    pub = os.path.join(BUNDLE, "SL_benchmark", "src", "summary_all_matrics.csv")
    res = ["%s=%s" % (m, os.path.join(P["work"], m, "out", "results_%s.tsv" % m.lower()))
           for m in have if os.path.exists(os.path.join(P["work"], m, "out",
                                                         "results_%s.tsv" % m.lower()))]
    if res and os.path.exists(pub):
        R.step("fidelity", ["fidelity.py", "--published", pub, "--results"] + res
               + ["--out", os.path.join(A, "fidelity_vs_published.tsv")],
               [os.path.join(A, "fidelity_vs_published.tsv")])

    for meth in ALT_METHODS:
        d = os.path.join(P["alt"], meth)
        if not os.path.isdir(d):
            continue
        R.step("alt_" + meth, ["study_meta.py", "--eval-dir", d, "--scores"] + scores
               + ["--boot", str(args.alt_boot),
                  "--out-study", os.path.join(A, "alt_labels", meth + ".study.tsv"),
                  "--out-meta", os.path.join(A, "alt_labels", meth + ".meta.tsv")],
               [os.path.join(A, "alt_labels", meth + ".meta.tsv")])


def stage_equivalence(R, P):
    A = P["analysis"]
    metas = []
    for label, f in (("main", "meta_analysis.tsv"), ("seeds", "seed_meta_analysis.tsv"),
                     ("degneg", "degneg_meta_analysis.tsv")):
        if os.path.exists(os.path.join(A, f)):
            metas.append("%s=%s" % (label, os.path.join(A, f)))
    for meth in ALT_METHODS:
        f = os.path.join(A, "alt_labels", meth + ".meta.tsv")
        if os.path.exists(f):
            metas.append("alt_%s=%s" % (meth, f))
    if metas:
        R.step("equivalence", ["equivalence.py", "--meta"] + metas
               + ["--out", os.path.join(A, "equivalence.tsv")],
               [os.path.join(A, "equivalence.tsv")])


def find_input(root, name):
    for base in (root, BUNDLE):
        if base and os.path.isdir(base):
            hits = sorted(glob.glob(os.path.join(base, "**", name), recursive=True))
            if hits:
                return hits[0]
    return None


def degree_scores(R, P):
    deg = os.path.join(P["analysis"], "scores_degree.npy")
    os.makedirs(P["analysis"], exist_ok=True)
    R.step("degree_baseline_only", ["degree_baseline.py", "--eval-dir", P["eval"], "--out", deg],
           [deg])
    return deg


def depmap_scores(P):
    return {k: os.path.join(P["depmap"], "scores_%s.npy" % k)
            for k in ("coexp", "coexp_abs", "coess", "coess_abs")}


def stage_depmap(R, P, args):
    out = list(depmap_scores(P).values())
    if all(os.path.exists(o) for o in out):
        print("skip  %-34s (outputs exist)" % "depmap_scores", flush=True)
        return
    src = {k: find_input(args.input_root, v) for k, v in DEPMAP_FILES.items()}
    if not all(src.values()):
        print("FAIL  depmap_scores: %s not found under %s" % (
            ", ".join(DEPMAP_FILES[k] for k, v in src.items() if not v), args.input_root),
            flush=True)
        return
    R.step("depmap_scores", ["build_depmap_scores.py", "--expression", src["expression"],
                             "--effect", src["effect"], "--out-dir", P["depmap"]], out)


def stage_featmodel(R, P):
    d = depmap_scores(P)
    os.makedirs(os.path.dirname(P["featmodel"]), exist_ok=True)
    R.step("feature_model", ["feature_model.py", "--eval-dir", P["degneg_eval"],
                             "--coexp", d["coexp"], "--coess", d["coess"], "--ppi", P["ppi"],
                             "--out", P["featmodel"]], [P["featmodel"]])


def loso_folds(P):
    return sorted(os.path.basename(d)[len("loso_"):]
                  for d in glob.glob(os.path.join(P["loso"], "loso_*")) if os.path.isdir(d))


def stage_loso(R, P, args):
    R.step("build_loso_sets", ["build_loso_sets.py", "--eval-dir", P["eval"], "--out-dir",
                               P["loso"], "--no-propensity"],
           [os.path.join(P["loso"], "loso_manifest.json")])
    deg = degree_scores(R, P)
    E = os.path.join(P["extra"], "loso")
    for s in loso_folds(P):
        fold = os.path.join(P["loso"], "loso_" + s)
        train(R, P, args, "NSF4SL", tag="LOSO_" + s, eval_dir=fold,
              extra=["--valid-name", "slkb_valid"])
        for junk in ("SL_benchmark", "data"):
            shutil.rmtree(os.path.join(P["work"], "NSF4SL_LOSO_" + s, junk), ignore_errors=True)
        sc = ["NSF4SL_LOSO=%s" % score_path(P, "NSF4SL", "LOSO_" + s),
              "NSF4SL=%s" % score_path(P, "NSF4SL"), "DEG=%s" % deg]
        R.step("loso_eval_" + s, ["loso_eval.py", "--fold-dir", fold, "--syn-train",
                                  os.path.join(P["eval"], "train.npz"), "--scores"] + sc
               + ["--boot", str(args.boot), "--out-dir", os.path.join(E, "loso_" + s)],
               [os.path.join(E, "loso_" + s, "slkb_meta.tsv")])
    for view in ("syn", "slkb"):
        st = sorted(glob.glob(os.path.join(E, "loso_*", view + "_study.tsv")))
        if st:
            R.step("loso_pool_" + view, ["meta_from_study.py", "--study"] + st
                   + ["--out", os.path.join(E, "loso_pooled_%s.tsv" % view)],
                   [os.path.join(E, "loso_pooled_%s.tsv" % view)])


def stage_extra(R, P, args):
    E = P["extra"]
    deg = degree_scores(R, P)
    boot = str(args.boot)
    dm = depmap_scores(P)
    sc = ["DEG=%s" % deg] + ["%s=%s" % (m, score_path(P, m)) for m in available(P, ALL_MODELS + NEW_MODELS)]
    sc += ["%s_DN=%s" % (m, score_path(P, m, "DN")) for m in DEGNEG_MODELS
           if os.path.exists(score_path(P, m, "DN"))]
    sc += ["%s=%s" % (k.upper(), dm[k]) for k in ("coexp", "coexp_abs", "coess", "coess_abs")
           if os.path.exists(dm[k])]
    if os.path.exists(P["featmodel"]):
        sc.append("FEATMODEL_DN=%s" % P["featmodel"])
    print("predictors for the consolidated analyses: %s" % ", ".join(x.split("=")[0] for x in sc))
    F = os.path.join(E, "final")
    os.makedirs(F, exist_ok=True)
    with open(os.path.join(F, "scores.txt"), "w") as fh:
        fh.write("\n".join(sc) + "\n")
    R.step("final_study_meta", ["study_meta.py", "--eval-dir", P["eval"], "--scores"] + sc
           + ["--boot", boot, "--out-study", os.path.join(F, "study_level.tsv"),
              "--out-meta", os.path.join(F, "meta_analysis.tsv")],
           [os.path.join(F, "meta_analysis.tsv")])
    R.step("final_study_meta_noppileak", ["study_meta.py", "--eval-dir", P["eval"], "--scores"]
           + sc + ["--boot", boot, "--exclude", LEAK_STUDIES,
                   "--out-study", os.path.join(F, "study_level_noppileak.tsv"),
                   "--out-meta", os.path.join(F, "meta_analysis_noppileak.tsv")],
           [os.path.join(F, "meta_analysis_noppileak.tsv")])
    R.step("final_ceiling",
           ["replicate_ceiling.py", "--eval-dir", P["eval"], "--original", P["original"],
            "--meta-table", P["meta_table"], "--entities", P["entities"], "--hgnc", P["hgnc"],
            "--scores"] + sc + ["--boot", boot,
                                "--out-stratum", os.path.join(F, "ceiling_strata.tsv"),
                                "--out-study", os.path.join(F, "ceiling_study.tsv"),
                                "--out-meta", os.path.join(F, "ceiling_meta.tsv")],
           [os.path.join(F, "ceiling_meta.tsv")])
    R.step("final_ceiling_no30033366",
           ["meta_from_study.py", "--study", os.path.join(F, "ceiling_study.tsv"),
            "--exclude", "30033366", "--analyses", "syn_matched,gene_matched",
            "--out", os.path.join(F, "ceiling_meta_no30033366.tsv")],
           [os.path.join(F, "ceiling_meta_no30033366.tsv")])

    def out(sub, name):
        os.makedirs(os.path.join(E, sub), exist_ok=True)
        return os.path.join(E, sub, name)

    R.step("cross_study", ["cross_study.py", "--eval-dir", P["eval"], "--boot", boot,
                           "--out", out("cross_study", "cross_study.tsv")],
           [out("cross_study", "cross_study.tsv")])
    pub = os.path.join(BUNDLE, "SL_benchmark", "src", "summary_all_matrics.csv")
    for seed in (123, 1, 2, 3):
        name = "cv_bench.tsv" if seed == 123 else "cv_bench_s%d.tsv" % seed
        R.step("cv_bench_%d" % seed, ["cv_bench.py", "--seed", str(seed), "--labels",
                                      P["train_labels"], "--ppi", P["ppi"], "--kg", P["kg"],
                                      "--published", pub, "--out", out("cv_bench", name)],
               [out("cv_bench", name)])
    R.step("gene_overlap", ["gene_overlap.py", "--eval-dir", P["eval"], "--scores"] + sc
           + ["--boot", boot, "--out", out("gene_overlap", "gene_overlap.tsv")],
           [out("gene_overlap", "gene_overlap.tsv")])
    R.step("gene_overlap_noppileak", ["gene_overlap.py", "--eval-dir", P["eval"], "--scores"]
           + sc + ["--boot", boot, "--exclude", LEAK_STUDIES,
                   "--out", out("gene_overlap", "gene_overlap_noppileak.tsv")],
           [out("gene_overlap", "gene_overlap_noppileak.tsv")])
    R.step("ppi_leak", ["ppi_leak.py", "--eval-dir", P["eval"], "--ppi", P["ppi"], "--kg",
                        P["kg"], "--out", out("ppi_leak", "ppi_leak.tsv")],
           [out("ppi_leak", "ppi_leak.tsv")])

    gx = ["DEG=%s" % deg]
    for name, path in (("NSF4SL", score_path(P, "NSF4SL")),
                       ("NSF4SL_DN", score_path(P, "NSF4SL", "DN")),
                       ("SLGNN", score_path(P, "SLGNN")), ("KG4SL", score_path(P, "KG4SL")),
                       ("MGE4SL", score_path(P, "MGE4SL"))):
        if os.path.exists(path):
            gx.append("%s=%s" % (name, path))
    for label, ev in (("random", P["eval"]), ("degneg", P["degneg_eval"])):
        f = out("gene_effects", "genefx_synlethdb_%s.tsv" % label)
        R.step("gene_effects_" + label, ["gene_effects.py", "--mode", "synlethdb", "--eval-dir",
                                         ev, "--scores"] + gx + ["--out", f], [f])
    f = out("gene_effects", "genefx_slkb.tsv")
    R.step("gene_effects_slkb", ["gene_effects.py", "--mode", "slkb", "--eval-dir", P["eval"],
                                 "--out", f], [f])

    tk = ["DEG=%s" % deg] + ["%s=%s" % (m, score_path(P, m)) for m in available(P, ALL_MODELS + NEW_MODELS)]
    tk += ["%s=%s" % (k.upper(), dm[k]) for k in ("coess", "coexp") if os.path.exists(dm[k])]
    R.step("topk", ["topk_hits.py", "--eval-dir", P["eval"], "--original", P["original"],
                    "--meta-table", P["meta_table"], "--entities", P["entities"], "--hgnc",
                    P["hgnc"], "--scores"] + tk + ["--out", out("topk", "topk_hits.tsv")],
           [out("topk", "topk_hits.tsv")])

    R.step("sim_power", ["sim_power.py", "--eval-dir", P["eval"], "--deg", deg, "--targets",
                         "0.5,0.52,0.53,0.55,0.6", "--reps", "40", "--boot", "200",
                         "--work", out("sim_power", "run"),
                         "--out", out("sim_power", "power.tsv")],
           [out("sim_power", "power.tsv")])


def predictors(R, P, deg=None, models=None):
    deg = deg or degree_scores(R, P)
    dm = depmap_scores(P)
    sc = ["DEG=%s" % deg]
    sc += ["%s=%s" % (m, score_path(P, m)) for m in available(P, models or ALL_MODELS + NEW_MODELS)]
    sc += ["%s_DN=%s" % (m, score_path(P, m, "DN")) for m in DEGNEG_MODELS
           if os.path.exists(score_path(P, m, "DN"))]
    sc += ["%s=%s" % (k.upper(), dm[k]) for k in ("coexp", "coexp_abs", "coess", "coess_abs")
           if os.path.exists(dm[k])]
    if os.path.exists(P["featmodel"]):
        sc.append("FEATMODEL_DN=%s" % P["featmodel"])
    sc += gcatsl_score(P, "main")
    return sc


def e_out(P, sub, name=None):
    d = os.path.join(P["e"], sub)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name) if name else d


def meta_step(R, P, args, name, eval_dir, sc, sub, extra=()):
    st, mt = e_out(P, sub, name + "_study.tsv"), e_out(P, sub, name + "_meta.tsv")
    R.step(name, ["study_meta.py", "--eval-dir", eval_dir, "--scores"] + sc
           + ["--boot", str(args.boot), "--out-study", st, "--out-meta", mt] + list(extra), [mt])
    return st


def drop_work_copies(P, d):
    for junk in ("SL_benchmark", "data"):
        shutil.rmtree(os.path.join(P["work"], d, junk), ignore_errors=True)


def stage_newmodels(R, P, args, only):
    for m in NEW_MODELS:
        if only is None or m in only:
            train(R, P, args, m)
            drop_work_copies(P, m)


def stage_final11(R, P, args):
    sc = predictors(R, P)
    meta_step(R, P, args, "final11_study_meta", P["eval"], sc, "final11")
    meta_step(R, P, args, "final11_study_meta_noppileak", P["eval"], sc, "final11",
              ["--exclude", LEAK_STUDIES])


def stage_hparam(R, P, args):
    deg = degree_scores(R, P)
    for name, params in HPARAM_GRID:
        tag = "HP_" + name
        mt = e_out(P, "hparam", name + "_meta.tsv")
        if not os.path.exists(mt):
            if not train(R, P, args, "NSF4SL", tag=tag, extra=["--params", json.dumps(params)]):
                continue
            drop_work_copies(P, "NSF4SL_" + tag)
            meta_step(R, P, args, "hparam_" + name, P["eval"],
                      ["NSF4SL_HP=%s" % score_path(P, "NSF4SL", tag), "DEG=%s" % deg], "hparam")
        if os.path.exists(mt) and os.path.exists(score_path(P, "NSF4SL", tag)):
            os.remove(score_path(P, "NSF4SL", tag))


def stage_mgesplits(R, P, args):
    for seed in MGE_SPLIT_SEEDS:
        d = os.path.join(P["out"], "eval_mgesplit_%d" % seed)
        R.step("build_mgesplit_%d" % seed,
               ["build_eval_sets.py", "--meta-table", P["meta_table"], "--train-labels",
                P["train_labels"], "--entities", P["entities"], "--hgnc", P["hgnc"],
                "--slkb-scores", P["original"], "--seed", str(seed), "--out-dir", d],
               [os.path.join(d, "train.npz")])
        tag = "SPLIT%d" % seed
        train(R, P, args, "MGE4SL", tag=tag, eval_dir=d)
        drop_work_copies(P, "MGE4SL_" + tag)
        log = os.path.join(R.logs, "train_MGE4SL_%s.log" % tag)
        if os.path.exists(log):
            shutil.copyfile(log, e_out(P, "mgesplits", "train_MGE4SL_%s.log" % tag))


def stage_timesplit(R, P, args, only):
    ev = P["ts_eval"]
    R.step("build_time_split",
           ["build_time_split.py", "--synlethdb", P["synlethdb"], "--years", P["pmid_years"],
            "--meta-table", P["meta_table"], "--train-labels", P["train_labels"],
            "--cutoff", str(TS_CUTOFF), "--out-dir", ev],
           [os.path.join(ev, "train.npz"), os.path.join(ev, "manifest.json")])
    deg = os.path.join(P["analysis"], "scores_degree_ts%d.npy" % TS_CUTOFF)
    R.step("degree_baseline_ts", ["degree_baseline.py", "--eval-dir", ev, "--out", deg], [deg])
    tag = "TS%d" % TS_CUTOFF
    for m in TS_MODELS:
        if only is None or m in only:
            train(R, P, args, m, tag=tag, eval_dir=ev, extra=["--valid-name", "ts_valid"])
            drop_work_copies(P, "%s_%s" % (m, tag))


def stage_tsmeta(R, P, args):
    ev = P["ts_eval"]
    deg = os.path.join(P["analysis"], "scores_degree_ts%d.npy" % TS_CUTOFF)
    tag = "TS%d" % TS_CUTOFF
    sc = ["DEG=%s" % deg] + ["%s=%s" % (m, score_path(P, m, tag)) for m in TS_MODELS
                             if os.path.exists(score_path(P, m, tag))]
    sc += gcatsl_score(P, "ts")
    meta_step(R, P, args, "timesplit_study_meta", ev, sc, "timesplit")


def stage_spidr(R, P, args):
    R.step("build_spidr_sets",
           ["build_spidr_sets.py", "--table3", P["spidr_table"], "--meta-table", P["meta_table"],
            "--entities", P["entities"], "--hgnc", P["hgnc"], "--train-labels",
            P["train_labels"], "--eval-dir", P["eval"], "--out-root", P["out"]],
           [os.path.join(P["spidr_eval"], "manifest.json"),
            os.path.join(P["spidr_mis_eval"], "manifest.json")])
    sc = predictors(R, P)
    for label, ev in (("spidr", P["spidr_eval"]), ("spidr_mis", P["spidr_mis_eval"])):
        meta_step(R, P, args, label + "_study_meta", ev, sc, "spidr")
        f = e_out(P, "spidr", label + "_gene_overlap.tsv")
        R.step(label + "_gene_overlap", ["gene_overlap.py", "--eval-dir", ev, "--scores"] + sc
               + ["--boot", str(args.boot), "--out", f], [f])
        f = e_out(P, "spidr", label + "_ppi_leak.tsv")
        R.step(label + "_ppi_leak", ["ppi_leak.py", "--eval-dir", ev, "--ppi", P["ppi"], "--kg",
                                     P["kg"], "--out", f], [f])


def stage_sens(R, P, args):
    sc = predictors(R, P)
    boot = str(args.boot)
    S = e_out(P, "sens")
    main = meta_step(R, P, args, "sens_main", P["eval"], sc, "sens")
    topk_degree_step(R, P, args, "slkb", P["eval"], sc, "sens")
    nol = meta_step(R, P, args, "sens_noppileak", P["eval"], sc, "sens",
                    ["--exclude", LEAK_STUDIES])
    for match, bins in (("sum", 5), ("sum", 10), ("sum", 40), ("joint", 4), ("joint", 6)):
        meta_step(R, P, args, "match_%s_%d" % (match, bins), P["eval"], sc, "matching",
                  ["--match", match, "--bins", str(bins)])
    tables = ["main=%s" % main, "noppileak=%s" % nol]
    ceil = os.path.join(P["extra"], "final", "ceiling_study.tsv")
    if os.path.exists(ceil):
        tables.append("ceiling=%s" % ceil)
    for view in ("syn", "slkb"):
        st = sorted(glob.glob(os.path.join(P["extra"], "loso", "loso_*", view + "_study.tsv")))
        if st:
            merged = os.path.join(S, "loso_%s_study.tsv" % view)
            with open(merged, "w") as fh:
                for i, f in enumerate(st):
                    lines = open(f).read().splitlines()
                    fh.write("\n".join(lines if i == 0 else lines[1:]) + "\n")
            tables.append("loso_%s=%s" % (view, merged))
    for label, sub in (("spidr", "spidr"), ("spidr_mis", "spidr"), ("timesplit", "timesplit"),
                       ("harle", "harle"), ("noslkb", "noslkb"), ("source", "source")):
        f = os.path.join(P["e"], sub, "%s_study_meta_study.tsv" % label)
        if os.path.exists(f):
            tables.append("%s=%s" % (label, f))
    R.step("meta_sensitivity", ["meta_sensitivity.py", "--study"] + tables
           + ["--out-tests", os.path.join(S, "tests.tsv"),
              "--out-pooled", os.path.join(S, "pooled.tsv")],
           [os.path.join(S, "pooled.tsv")])
    f = e_out(P, "cellline", "cellline_dependence.tsv")
    R.step("cellline_dependence", ["cellline_dependence.py", "--eval-dir", P["eval"],
                                   "--scores"] + sc + ["--boot", boot, "--out", f], [f])
    dm = depmap_scores(P)
    pre = e_out(P, "error", "error")
    R.step("error_analysis", ["error_analysis.py", "--eval-dir", P["eval"], "--meta-table",
                              P["meta_table"], "--hgnc", P["hgnc"], "--ppi", P["ppi"], "--kg",
                              P["kg"], "--coexp", dm["coexp"], "--scores"] + sc
           + ["--out-prefix", pre], [pre + "_topk.tsv"])
    f = e_out(P, "indomain", "in_domain.tsv")
    R.step("in_domain", ["in_domain.py", "--eval-dir", P["eval"], "--meta-table", P["meta_table"],
                         "--hgnc", P["hgnc"], "--ppi", P["ppi"], "--kg", P["kg"],
                         "--coexp", dm["coexp"], "--coess", dm["coess"], "--out", f], [f])


def topk_degree_step(R, P, args, name, eval_dir, sc, sub):
    f = e_out(P, sub, name + "_topk_vs_degree.tsv")
    R.step(name + "_topk_vs_degree", ["topk_vs_degree.py", "--eval-dir", eval_dir, "--scores"] + sc
           + ["--boot", str(args.boot), "--out", f], [f])


def stage_spidr_extra(R, P, args):
    sc = predictors(R, P)
    topk_degree_step(R, P, args, "spidr", P["spidr_eval"], sc, "spidr")
    topk_degree_step(R, P, args, "spidr_mis", P["spidr_mis_eval"], sc, "spidr")
    f = e_out(P, "spidr", "crossline.tsv")
    R.step("spidr_crossline", ["spidr_crossline.py", "--table4", P["spidr_table4"], "--eval-dir",
                               P["spidr_eval"], "--meta-table", P["meta_table"], "--entities",
                               P["entities"], "--hgnc", P["hgnc"], "--scores"] + sc
           + ["--boot", str(args.boot), "--out", f], [f])
    dm = depmap_scores(P)
    f = e_out(P, "spidr", "in_domain_spidr.tsv")
    R.step("in_domain_spidr", ["in_domain.py", "--eval-dir", P["spidr_eval"], "--meta-table",
                               P["meta_table"], "--hgnc", P["hgnc"], "--ppi", P["ppi"], "--kg",
                               P["kg"], "--coexp", dm["coexp"], "--coess", dm["coess"],
                               "--out", f], [f])


def stage_harle(R, P, args):
    R.step("build_harle_sets",
           ["build_harle_sets.py", "--table", P["harle_table"], "--meta-table", P["meta_table"],
            "--entities", P["entities"], "--hgnc", P["hgnc"], "--train-labels",
            P["train_labels"], "--eval-dir", P["eval"], "--slkb-scores", P["original"],
            "--out-root", P["out"]],
           [os.path.join(P["harle_eval"], "manifest.json")])
    sc = predictors(R, P)
    meta_step(R, P, args, "harle_study_meta", P["harle_eval"], sc, "harle")
    topk_degree_step(R, P, args, "harle", P["harle_eval"], sc, "harle")


def build_source(R, P, mode):
    d = P["noslkb_eval"] if mode == "noslkb" else P["source_eval"]
    cmd = ["build_source_sets.py", "--mode", mode, "--synlethdb", P["synlethdb"],
           "--meta-table", P["meta_table"], "--train-labels", P["train_labels"], "--out-dir", d]
    if mode == "noslkb":
        cmd += ["--eval-dir", P["eval"]]
    R.step("build_%s_sets" % mode, cmd, [os.path.join(d, "source_manifest.json")])
    return d


def stage_retrain(R, P, args, only, mode):
    d = build_source(R, P, mode)
    deg = os.path.join(P["analysis"], "scores_degree_%s.npy" % mode)
    R.step("degree_baseline_" + mode, ["degree_baseline.py", "--eval-dir", d, "--out", deg], [deg])
    tag = mode.upper()
    for m in TS_MODELS:
        if only is None or m in only:
            train(R, P, args, m, tag=tag, eval_dir=d, extra=["--valid-name", mode + "_valid"])
            drop_work_copies(P, "%s_%s" % (m, tag))


def stage_retrain_meta(R, P, args, mode):
    d = P["noslkb_eval"] if mode == "noslkb" else P["source_eval"]
    deg = os.path.join(P["analysis"], "scores_degree_%s.npy" % mode)
    tag = mode.upper()
    sc = ["DEG=%s" % deg] + ["%s=%s" % (m, score_path(P, m, tag)) for m in TS_MODELS
                             if os.path.exists(score_path(P, m, tag))]
    sc += gcatsl_score(P, mode)
    meta_step(R, P, args, mode + "_study_meta", d, sc, mode)
    if mode == "noslkb":
        meta_step(R, P, args, mode + "_study_meta_noppileak", d, sc, mode,
                  ["--exclude", LEAK_STUDIES])


def stage_gcatsl(R, P, args, only):
    R.step("build_eval_sets",
           ["build_eval_sets.py", "--meta-table", P["meta_table"], "--train-labels",
            P["train_labels"], "--entities", P["entities"], "--hgnc", P["hgnc"],
            "--slkb-scores", P["original"], "--out-dir", P["eval"]],
           [os.path.join(P["eval"], "train.npz"), os.path.join(P["eval"], "manifest.json")])
    stage_timesplit(R, P, args, set())
    for mode in ("noslkb", "source"):
        stage_retrain(R, P, args, set(), mode)
    runs = [("main", P["eval"], ()), ("ts", P["ts_eval"], ("--valid-name", "ts_valid")),
            ("noslkb", P["noslkb_eval"], ("--valid-name", "noslkb_valid")),
            ("source", P["source_eval"], ("--valid-name", "source_valid"))]
    for kind, ev, extra in runs:
        if only is None or kind in only:
            train(R, P, args, "GCATSL", tag=GCATSL_TAGS[kind], eval_dir=ev, extra=list(extra))
            drop_work_copies(P, "GCATSL_" + GCATSL_TAGS[kind])


def main(argv=None):
    args = parse_args(argv)
    P = paths(args)
    os.makedirs(P["out"], exist_ok=True)
    os.makedirs(os.path.join(P["analysis"], "alt_labels"), exist_ok=True)
    hours = args.hours
    if hours is None and os.path.isdir("/kaggle/working"):
        hours = 11.25
    R = Runner(P["out"], hours, args.skip)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    print("output folder: %s" % P["out"])
    import_previous(P, args.import_root)
    if args.reuse_scores:
        reuse_scores(P, args.reuse_scores)
    only = set(args.models.split(",")) if args.models else None

    if "data" in stages:
        stage_data(R, P)
    if "cpu" in stages:
        for m in CPU_MODELS:
            if only is None or m in only:
                train(R, P, args, m)
    if "gpu" in stages:
        for m in GPU_MODELS:
            if only is None or m in only:
                train(R, P, args, m)
    if "seeds" in stages:
        for m in SEED_MODELS:
            for s in SEEDS:
                train(R, P, args, m, tag="s%d" % s, extra=["--train-seed", str(s)])
    if "control" in stages:
        for m in CONTROL_MODELS:
            train(R, P, args, m, tag="ctrl", eval_dir=P["ctrl_eval"],
                  extra=["--valid-name", "k562_valid"])
    if "degneg" in stages:
        for m in DEGNEG_MODELS:
            train(R, P, args, m, tag="DN", eval_dir=P["degneg_eval"])
    if "analysis" in stages:
        stage_analysis(R, P, args)
        stage_equivalence(R, P)
    if "depmap" in stages:
        stage_depmap(R, P, args)
    if "featmodel" in stages:
        stage_featmodel(R, P)
    if "loso" in stages:
        stage_loso(R, P, args)
    if "extra" in stages:
        stage_extra(R, P, args)
    if "gcatsl" in stages:
        stage_gcatsl(R, P, args, only)
    if "newmodels" in stages:
        stage_newmodels(R, P, args, only)
    if "final11" in stages:
        stage_final11(R, P, args)
    if "hparam" in stages:
        stage_hparam(R, P, args)
    if "mgesplits" in stages:
        stage_mgesplits(R, P, args)
    if "timesplit" in stages:
        stage_timesplit(R, P, args, only)
    if "tsmeta" in stages:
        stage_tsmeta(R, P, args)
    if "spidr" in stages:
        stage_spidr(R, P, args)
        stage_spidr_extra(R, P, args)
    if "harle" in stages:
        stage_harle(R, P, args)
    for mode in ("noslkb", "source"):
        if mode in stages:
            stage_retrain(R, P, args, only, mode)
        if mode + "meta" in stages:
            stage_retrain_meta(R, P, args, mode)
    if "sens" in stages:
        stage_sens(R, P, args)
    if "compare" in stages:
        if os.path.exists(os.path.join(P["analysis"], "meta_analysis.tsv")):
            R.step("compare", ["compare.py", "--out", P["out"], "--reference", P["reference"],
                               "--skip", "analysis_extra"],
                   [os.path.join(P["out"], "comparison.tsv")])
        if os.path.isdir(P["extra"]):
            R.step("compare_extra", ["compare.py", "--out", P["out"], "--reference",
                                     P["reference"], "--only", "analysis_extra",
                                     "--report", "comparison_extra.tsv"],
                   [os.path.join(P["out"], "comparison_extra.tsv")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
