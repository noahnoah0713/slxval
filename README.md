# slxval — degree-matched external validation of synthetic-lethality predictors

Code and result tables for the study *No better than gene degree, far short of
a repeat experiment: degree-matched external validation of synthetic lethality
prediction on combinatorial CRISPR screens*.

Seventeen predictors, including the ten models of the benchmark of Feng et al.
(*Nat Commun* 15:9058, 2024), are scored on eight combinatorial CRISPR screens
from the Synthetic Lethality Knowledge Base and on two screens that contributed
nothing to the training database. Negatives are reweighted so that their gene
degree distribution matches the positives, which drives a degree-only baseline
to one half. Replicate measurements within the same screens are scored as
predictors to give a ceiling achieved by an experiment rather than a model.

## What you need before running

None of the input data is redistributed here. Obtain it from the sources below
and point `--input-root` at the directory that holds it.

| Data | Source |
| --- | --- |
| SL_benchmark harness and SynLethDB `human_sl_9845` | `github.com/JieZheng-ShanghaiTech/SL_benchmark` |
| SLKB combinatorial CRISPR screens | Synthetic Lethality Knowledge Base |
| SPIDR screen | Fielden et al., *Nature* (2025), supplementary tables |
| Harle screen | Harle et al. (2025), additional file 1 |
| DepMap co-expression and co-essentiality | DepMap portal |
| HGNC symbol map | `hgnc_complete_set.txt`, HGNC |

## Running

`run_all.py` is the driver. It invokes the scripts beside it by bare name, so
they must stay at the top level of this directory.

    python run_all.py --stages data,cpu,gpu,analysis --input-root /path/to/data

Stages are listed in `STAGES` at the top of `run_all.py`. Every step writes its
outputs under `out/` and appends a row to `out/steps.tsv` with its exit code
and wall-clock seconds. A step whose outputs already exist is skipped and
leaves no row, so an empty `steps.tsv` means everything was skipped rather than
that nothing ran.

`out/` is not tracked. A fresh clone has to compute its results.

## Layout

    run_all.py          pipeline driver
    build_*.py          evaluation-set construction
    study_meta.py       per-study bootstrap and random-effects meta-analysis
    matched_eval.py     degree matching weights
    gene_bootstrap.py   gene-level bootstrap
    equivalence.py      two one-sided tests
    meta_sensitivity.py multiple-comparison correction across analysis families
    replicate_ceiling.py replicate measurements scored as predictors
    compat/             minimal stand-ins for dgl and torch_scatter, written
                        for this project so the upstream models run without
                        those packages
    selftest/           small synthetic fixtures; gene symbols are real HGNC
                        names, the scores are made up
    scripts/container/  shell wrappers used for the container runs

## Reproducibility

Random seeds are fixed in the driver and recorded with every result. Analyses
reported in the manuscript were run on Kaggle notebooks; the one exception is
noted where it occurs, the singular value decomposition in CMFW, which was
computed on the central processing unit.

## Use of large language models

A large language model was used to assist with code review, with the drafting
and editing of the manuscript, and with the construction of figures and tables.
It is not an author and made no authorship-level contribution. The use is
disclosed in the manuscript's Methods section. See `CLAUDE.md`.
