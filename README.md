# slxval

Degree-matched external validation of synthetic-lethality prediction models on
combinatorial CRISPR screens, with a replicate-experiment ceiling.

Seventeen published predictors and a degree baseline are scored on eight
combinatorial CRISPR screens. Negative pairs are reweighted so that their gene
degree distribution matches the positives', which removes the advantage a
predictor gets from simply ranking well-studied genes highly. The same screens
supply a ceiling: one replicate measurement scored as a predictor of another.

## Layout

| path | what it holds |
| --- | --- |
| `*.py` (root) | the pipeline. `run_all.py` is the driver; every other script is one stage it runs |
| `slxval/` | shared library: gene identifier mapping, evaluation-set audit, external-screen readers |
| `compat/` | stand-ins for packages some published models import but that no longer install |
| `results/` | the result tables the paper reports. `results/README.md` and `results/MANIFEST.tsv` give their provenance |
| `figures/` | figure scripts |
| `docs/` | which models can score genes outside the 9,845-gene training space |
| `.githooks/` | rejects AI attribution in commit messages |

The root is deliberately flat. `run_all.py` launches each stage as a subprocess
by bare filename with the repository root as the working directory, the stages
import one another by plain module name, and `compat/` is added to `sys.path`
by path at run time. Moving these into subdirectories would break all three.

## Running it

```
python run_all.py --input-root <dir> --out-root out --stages data,cpu,gpu,analysis
```

`--stages` selects what to run; `run_all.py --help` lists them. A stage whose
outputs already exist is skipped, so a run can be resumed.

`run_all.py` expects its parent directory to hold `data_small/`, `data_raw/`,
`reference/` and a checkout of the SL_benchmark repository. Nothing under
`out/` is tracked here, so a fresh clone has to compute its results rather than
read them.

`patch_repo.py` adapts the SL_benchmark sources to current TensorFlow. Run it
against that checkout before the first GPU stage.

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

`prepare_external.py` builds the external evaluation sets once those files are
in place.

## Reproducing the paper's numbers

The tables under `results/` were produced on Kaggle. `MANIFEST.tsv` names, for
each table, the notebook that produced it and the path `run_all.py` writes it
to, so a run of this code can be compared against it file by file. Result files
keep the names the pipeline gives them and are not renamed.

## Citing

See `CITATION.cff`.

## License

MIT, see `LICENSE`.

## Use of large language models

A large language model was used while developing this code and preparing the
manuscript. It is not an author or contributor: authorship carries
accountability a model cannot hold. The use is disclosed in the manuscript's
Methods section. See `CLAUDE.md` for the rules this repository enforces.
