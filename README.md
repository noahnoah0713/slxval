# slxval

Degree-matched external validation of synthetic-lethality prediction models on
combinatorial CRISPR screens, with a replicate-experiment ceiling.

## What it found

Seventeen published predictors and a degree baseline were scored on eight
combinatorial CRISPR screens. Negative pairs are reweighted so their gene
degree distribution matches the positives', which removes the credit a
predictor gets for simply ranking well-studied genes highly.

| | pooled AUROC gain over the degree baseline |
| --- | --- |
| a repeat of the experiment itself | **+0.221** [+0.160, +0.283] |
| the best of seventeen predictors | **+0.034** [+0.005, +0.063] |
| the other sixteen | intervals overlapping zero |

The degree baseline, which only adds the two genes' training degrees, scores
0.4985 after matching. A replicate measurement of the same screen beats it by
about six and a half times as much as the best model does. Of 1,358 tests
corrected together, two reach significance in the primary analysis, both for
one feature-based control on one screen.

## Layout

| path | what it holds |
| --- | --- |
| `src/` | the pipeline. `run_all.py` is the driver; every other script is one stage it runs |
| `src/slxval/` | shared library: gene identifier mapping, evaluation-set audit, external-screen readers |
| `src/compat/` | stand-ins for packages some published models import but that no longer install |
| `results/` | the result tables the paper reports, with `README.md` and `MANIFEST.tsv` giving their provenance |
| `docs/` | which models can score genes outside the 9,845-gene training space |
| `.githooks/` | rejects AI attribution in commit messages |

`src/` is deliberately flat. `run_all.py` launches each stage as a subprocess
by bare filename with `src/` as the working directory, the stages import one
another by plain module name, and `compat/` is added to `sys.path` by path at
run time. Splitting them into subdirectories would break all three.

## Running it

```
python src/run_all.py --input-root <dir> --out out --stages data,cpu,gpu,analysis
```

`--stages` selects what to run; `src/run_all.py --help` lists them. A stage
whose outputs already exist is skipped, so a run can be resumed.

The pipeline expects the directory *containing* this repository to hold
`data_small/`, `data_raw/`, `reference/` and a checkout of the SL_benchmark
repository. Nothing under `out/` is tracked here, so a fresh clone has to
compute its results rather than read them.

`src/patch_repo.py` adapts the SL_benchmark sources to current TensorFlow; run
it against that checkout before the first GPU stage. `src/prepare_external.py`
builds the external evaluation sets once the data below is in place.

## Data

Nothing is redistributed. Each source is obtained from its own publisher.

| data | source |
| --- | --- |
| SynLethDB `human_sl_9845` training pairs | SynLethDB 2.0 |
| SLKB combinatorial CRISPR screens | SLKB |
| SPIDR screen | Fielden et al., *Nature*, 2025 |
| Harle screen | Harle et al., 2025 |
| Gene dependency profiles | DepMap |
| Protein interactions, knowledge graph, gene identifiers | as cited in the manuscript's Methods |
| Published benchmark scores | Feng et al., *Nat Commun* 15:9058, 2024 |

## Reproducing the paper's numbers

The tables under `results/` were produced on Kaggle. `MANIFEST.tsv` names, for
each table, the notebook that produced it and the path `run_all.py` writes it
to, so a run of this code can be compared against it file by file. Result
files keep the names the pipeline gives them and are not renamed.

## Citing

See `CITATION.cff`.

## License

MIT, see `LICENSE`.

## Use of large language models

A large language model was used while developing this code and preparing the
manuscript. It is not an author or contributor: authorship carries
accountability a model cannot hold. The use is disclosed in the manuscript's
Methods section. See `CLAUDE.md` for the rules this repository enforces.
