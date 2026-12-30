# slxval

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25782806-blue)](https://doi.org/10.5281/zenodo.25782806)
[![Python](https://img.shields.io/badge/python-3.13-blue)](#reproducibility)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Code and result tables for the study *No better than gene degree, far short of
a repeat experiment: degree-matched external validation of synthetic lethality
prediction on combinatorial CRISPR screens*.

## Summary

Seventeen predictors, including the ten models of the benchmark of Feng et al.
(*Nat Commun* 15:9058, 2024), are scored on eight combinatorial CRISPR screens
from the Synthetic Lethality Knowledge Base and on two screens that contributed
nothing to the training database. Negative pairs are reweighted so that their
gene degree distribution matches the positives', which drives a degree-only
baseline to one half and removes the credit a predictor earns by ranking
well-studied genes highly. Replicate measurements within the same screens are
scored as predictors, giving a ceiling reached by an experiment rather than a
model.

Pooled across the eight screens, gain in AUROC over the degree baseline:

| | gain | 95% CI |
| :--- | ---: | :--- |
| A repeat of the experiment | **+0.221** | +0.160 to +0.283 |
| Best of the seventeen predictors | **+0.034** | +0.005 to +0.063 |
| The other sixteen | — | intervals overlapping zero |

The degree baseline, which only adds the two genes' training degrees, scores
0.4985 after matching. A repeat of the experiment beats it by about six and a
half times as much as the best model does. Of 1,358 tests corrected together,
two reach significance in the primary analysis, both for one feature-based
control on one screen.

## What you need before running

None of the input data is redistributed here. Obtain it from the sources below.

| data | source |
| :--- | :--- |
| SL_benchmark harness and SynLethDB `human_sl_9845` | `github.com/JieZheng-ShanghaiTech/SL_benchmark` |
| SLKB combinatorial CRISPR screens | Synthetic Lethality Knowledge Base |
| SPIDR screen | Fielden et al., *Nature* (2025), supplementary tables |
| Harle screen | Harle et al. (2025), additional file 1 |
| DepMap co-expression and co-essentiality | DepMap portal |
| HGNC symbol map | `hgnc_complete_set.txt`, HGNC |

`run_all.py` reads `data_raw/`, `data_small/`, `reference/` and the
SL_benchmark checkout from the directory *containing* this repository.
`--input-root`, which defaults to `/kaggle/input`, is searched first for the
DepMap files and is passed on to the model runner.

## Running

```sh
python src/run_all.py --stages data,cpu,gpu,analysis --input-root /path/to/data
```

The stages are listed in `STAGES` near the top of `src/run_all.py`. Every step
writes its outputs under `out/` and appends a row to `out/steps.tsv` with its
exit code and wall-clock seconds. **A step whose outputs already exist is
skipped and leaves no row**, so an empty `steps.tsv` means everything was
skipped rather than that nothing ran. This also makes a run resumable.

`out/` is not tracked here, so a fresh clone has to compute its results rather
than read them.

Before the first GPU stage, run `src/patch_repo.py` against the SL_benchmark
checkout to adapt its sources to current TensorFlow. `src/prepare_external.py`
builds the external evaluation sets once the data above is in place.

## Layout

| path | contents |
| :--- | :--- |
| `src/run_all.py` | the driver: every stage, in order, with the resume journal |
| `src/build_*.py` | evaluation-set construction |
| `src/matched_eval.py` | degree-matching weights |
| `src/gene_bootstrap.py` | gene-level bootstrap |
| `src/study_meta.py` | per-study bootstrap and random-effects meta-analysis |
| `src/meta_sensitivity.py` | multiple-comparison correction across analysis families |
| `src/equivalence.py` | two one-sided tests |
| `src/replicate_ceiling.py` | replicate measurements scored as predictors |
| `src/slxval/` | shared library: identifier mapping, evaluation-set audit, external-screen readers |
| `src/compat/` | minimal stand-ins for `dgl` and `torch_scatter`, written for this project so the upstream models run without those packages |
| `results/` | the result tables the paper reports, with `README.md` and `MANIFEST.tsv` giving their provenance |
| `docs/` | which models can score genes outside the 9,845-gene training space |

`src/` is flat on purpose. `run_all.py` launches each stage as a subprocess by
bare filename with `src/` as the working directory, the stages import one
another by plain module name, and `compat/` is added to `sys.path` by path at
run time. Splitting them into subdirectories would break all three.

## Reproducibility

Random seeds are fixed in the driver and recorded with every result.

The analyses reported in the manuscript were run on Kaggle notebooks. Every
model run writes a `run_info_<model>.json` beside its scores holding the
interpreter and library versions it saw, so a later run can be compared
against the ones behind the manuscript. Across the 85 recorded runs:

| | versions recorded, with the number of runs |
| :--- | :--- |
| Python | 3.13.18 (64), 3.13.16 (21) |
| NumPy | 2.1.3 (67), 2.5.3 (18) |
| SciPy | 1.16.3 (67), 1.18.1 (18) |
| scikit-learn | 1.6.1 (67), 1.9.1 (18) |
| TensorFlow | 2.21.0 |

Kaggle changed its image partway through, which is why two sets appear. The
counts do not line up across rows, so the versions above are reported per
library rather than as two fixed environments. Nothing in the pipeline pins a
version; these are what the runs saw.

One computation is not fully determined by the seed: where cuSOLVER is unavailable
alongside TensorFlow, `torch.svd` is retried with MAGMA and then on the central
processing unit, and the run prints a note saying which was used.

The tables under `results/` are the ones the paper reports.
`results/MANIFEST.tsv` names, for each table, the notebook that produced it and
the path `run_all.py` writes it to, so a run of this code can be compared
against it file by file. Result files keep the names the pipeline gives them
and are not renamed.

## Citing

If you use this software or its result tables, please cite the archived release:

> Lee, N. (2026). *slxval: degree-matched external validation of
> synthetic-lethality predictors on combinatorial CRISPR screens*. Zenodo.
> https://doi.org/10.5281/zenodo.25782806

[10.5281/zenodo.25782806](https://doi.org/10.5281/zenodo.25782806) resolves to
whichever release is latest, so a citation to it stays valid as versions are
added; each release also carries a DOI of its own. GitHub's "Cite this
repository" button reads the same metadata from [`CITATION.cff`](CITATION.cff).

## License

MIT, see `LICENSE`.
