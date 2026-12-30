<h1 align="center">slxval</h1>

<p align="center">
  Degree-matched external validation of synthetic-lethality prediction<br>
  on combinatorial CRISPR screens, against a replicate-experiment ceiling.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
</p>

---

Seventeen published predictors and a degree baseline are scored on eight
combinatorial CRISPR screens. Negative pairs are reweighted so that their gene
degree distribution matches the positives', which removes the credit a
predictor earns by ranking well-studied genes highly. The same screens supply a
ceiling: one replicate measurement scored as a predictor of another.

Pooled across the eight screens, gain in AUROC over the degree baseline:

|                                  |       gain | 95% CI             |
| :------------------------------- | ---------: | :----------------- |
| A repeat of the experiment       | **+0.221** | +0.160 to +0.283   |
| Best of the seventeen predictors | **+0.034** | +0.005 to +0.063   |
| The other sixteen                |          — | overlapping zero   |

The baseline, which only adds the two genes' training degrees, scores 0.4985
after matching. A repeat of the experiment beats it by about six and a half
times as much as the best model does. Of 1,358 tests corrected together, two
reach significance in the primary analysis, both for one feature-based control
on one screen.

## Quick start

```sh
python src/run_all.py --input-root <dir> --out out --stages data,cpu,gpu,analysis
```

`--stages` selects what to run and `src/run_all.py --help` lists them. A stage
whose outputs already exist is skipped, so a run can be resumed.

The pipeline expects the directory *containing* this repository to hold
`data_small/`, `data_raw/`, `reference/` and a checkout of SL_benchmark.
Nothing under `out/` is tracked, so a fresh clone has to compute its results
rather than read them.

Before the first GPU stage, run `src/patch_repo.py` against that checkout to
adapt its sources to current TensorFlow. `src/prepare_external.py` builds the
external evaluation sets once the data below is in place.

## Layout

| path           | contents                                                              |
| :------------- | :-------------------------------------------------------------------- |
| `src/`         | the pipeline — `run_all.py` drives it, every other script is one stage |
| `src/slxval/`  | shared library: identifier mapping, set audit, external-screen readers |
| `src/compat/`  | stand-ins for packages some published models import but cannot install |
| `results/`     | the tables the paper reports, with `MANIFEST.tsv` giving provenance    |
| `docs/`        | which models can score genes outside the 9,845-gene training space     |

`src/` is flat on purpose. `run_all.py` launches each stage as a subprocess by
bare filename with `src/` as the working directory, the stages import one
another by plain module name, and `compat/` is added to `sys.path` by path at
run time.

## Data

Nothing is redistributed. Each source comes from its own publisher.

| data                                       | source                              |
| :----------------------------------------- | :---------------------------------- |
| SynLethDB `human_sl_9845` training pairs    | SynLethDB 2.0                       |
| SLKB combinatorial CRISPR screens           | SLKB                                |
| SPIDR screen                                | Fielden et al., *Nature*, 2025      |
| Harle screen                                | Harle et al., 2025                  |
| Gene dependency profiles                    | DepMap                              |
| Interactions, knowledge graph, identifiers  | as cited in the Methods             |
| Published benchmark scores                  | Feng et al., *Nat Commun* 15 (2024) |

## Reproducing the paper's numbers

The tables under `results/` were produced on Kaggle. `results/MANIFEST.tsv`
names, for each table, the notebook that produced it and the path `run_all.py`
writes it to, so a run of this code can be compared against it file by file.
Result files keep the names the pipeline gives them.

## Citing

See [`CITATION.cff`](CITATION.cff). Released under the MIT License.
