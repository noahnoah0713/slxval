# Result tables

Every table here was produced by a Kaggle notebook run of the pipeline in this
repository. Filenames are the ones the pipeline writes and are not changed, so
that a verification script can find them. Each table is present in exactly one
version: where an analysis was recomputed after more predictors became
available, only the later version is kept.

`MANIFEST.tsv` lists every file with what it holds, the notebook that
produced it and the path the pipeline writes it to, so a reproduction can be
compared file by file. Its `n_predictors` column counts the distinct values of
the table's own `model` column, which for most tables is the predictors and for
a few is the variants being compared.

`predictors` below counts the scoring columns, including the degree baseline
DEG. Seventeen predictors plus DEG is the full set; the ceiling tables add
three replicate-derived predictors on top of that.

## main — the primary evaluation on eight SLKB screens

| file | predictors | notebook |
| --- | --- | --- |
| `sens_main_study.tsv` | 18 | `slxval-repro-sens2` |
| `sens_main_meta.tsv` | 18 | `slxval-repro-sens2` |
| `sens_noppileak_meta.tsv` | 18 | `slxval-repro-sens2` |
| `final11_study_meta_meta.tsv` | 18 | `slxval-repro-analysis3` |
| `final11_study_meta_noppileak_meta.tsv` | 18 | `slxval-repro-analysis3` |

`sens_*` pools the eight screens at twenty quantile bins; `noppileak` repeats
it with the two screens that also serve as training sources removed.

## ceiling — replicate measurements scored as predictors

| file | predictors | notebook |
| --- | --- | --- |
| `ceiling_study.tsv` | 21 | `slxval-repro-ceiling2` |
| `ceiling_meta.tsv` | 21 | `slxval-repro-ceiling2` |
| `ceiling_meta_no30033366.tsv` | 21 | `slxval-repro-ceiling2` |
| `ceiling_strata.tsv` | 21 | `slxval-repro-ceiling2` |

Twenty-one is DEG, the seventeen predictors, and REPLICATE, REPL_CALL and
SCREENDEG, which are measurements rather than models.

## matching — sensitivity to how the degree bins are cut

| file | bins | notebook |
| --- | --- | --- |
| `match_sum_5_meta.tsv` | 5 on summed degree | `slxval-repro-cellline` |
| `match_sum_10_meta.tsv` | 10 on summed degree | `slxval-repro-sens2` |
| `match_sum_40_meta.tsv` | 40 on summed degree | `slxval-repro-cellline` |
| `match_joint_4_meta.tsv` | 4 on each gene separately | `slxval-repro-cellline` |
| `match_joint_6_meta.tsv` | 6 on each gene separately | `slxval-repro-cellline` |

The twenty-bin scheme used in the main analysis is `main/sens_main_meta.tsv`.

## external — screens that contributed nothing to the training database

| file | notebook |
| --- | --- |
| `spidr_study_meta_meta.tsv` | `slxval-repro-analysis3` |
| `spidr_mis_study_meta_meta.tsv` | `slxval-repro-analysis3` |
| `harle_study_meta_meta.tsv` | `slxval-repro-analysis3` |
| `spidr_topk_vs_degree.tsv` | `slxval-repro-analysis3` |
| `slkb_topk_vs_degree.tsv` | `slxval-repro-sens2` |

The `topk` tables give hits retrieved in the top fraction of each ranking
against the number expected by chance.

## leakage — controls for training pairs that recur in the screens

| file | predictors | notebook |
| --- | --- | --- |
| `noslkb_study_meta_meta.tsv` | 11 | `slxval-repro-meta3` |
| `source_study_meta_meta.tsv` | 11 | `slxval-repro-meta3` |
| `ppi_leak.tsv` | n/a | `slxval-repro-extra` |

Eleven is DEG plus the ten benchmark models, which are the models that were
retrained after deleting every training pair occurring in any screen.

## depth — where the learnable signal is

| file | notebook |
| --- | --- |
| `in_domain.tsv` | `slxval-repro-cpu3` |
| `cellline_dependence.tsv` | `slxval-repro-cellline` |
| `loso_pooled_syn.tsv` | `slxval-repro-extra` |
| `loso_pooled_slkb.tsv` | `slxval-repro-extra` |
| `error_topk.tsv` | `slxval-repro-sens2` |
| `error_enrichment.tsv` | `slxval-repro-sens2` |
| `error_auroc.tsv` | `slxval-repro-sens2` |

Leave-one-study-out was run for NSF4SL only.

## stats — correction, equivalence, seed stability, power

| file | notebook |
| --- | --- |
| `tests17.tsv` | `slxval-repro-meta4` |
| `pooled17.tsv` | `slxval-repro-meta4` |
| `equivalence17.tsv` | `slxval-repro-equiv` |
| `equivalence17_m002.tsv` | `slxval-repro-equiv` |
| `equivalence17_m010.tsv` | `slxval-repro-equiv` |
| `seed_slmgae_meta.tsv` | `slxval-repro-seeds` |
| `seed_slmgae_study.tsv` | `slxval-repro-seeds` |
| `timesplit_study_meta_meta.tsv` | `slxval-repro-sens` |
| `power.tsv` | `slxval-repro-extra` |

`tests17.tsv` holds every test in the study, 1,358 of them, corrected together
by Benjamini-Hochberg; the `q_bh` column is the adjusted value and `p` the
uncorrected one. The three `equivalence17*` files are the same two one-sided
tests at margins of 0.05, 0.02 and 0.10. `seed_slmgae_*` compares SLMGAE
trained under its original seed and two further seeds. The time split covers
DEG and five models, which are the models retrained on pre-2015 pairs.
