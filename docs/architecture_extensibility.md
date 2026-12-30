# Which models can score genes outside the 9,845-gene space

Code-level determination against the SL_benchmark checkout. PiLSL excluded.

## The unified id space is larger than the models use

`data/fin_entities.csv` defines 54,012 unified ids:

| entity type | n |
|---|---|
| Gene | 25,260 |
| BP / MF / CC (GO) | 17,576 |
| SideEffect | 5,702 |
| Pathway | 2,069 |
| Compound | 2,065 |
| other | 1,340 |

25,259 distinct gene symbols; 9,844 carry an id below 9,845 and 15,415 do not.
`fin_entities.csv` is therefore *the same* id space as `meta_table_9845.csv`,
not a different one - an earlier note in README.md said otherwise and was wrong.

`fin_kg_wo_sl_9845.csv` holds 2,233,172 triples over all 54,012 ids under 24
relation types, so `preprocess.load_kg` returns `n_entity = 54012`. The
knowledge graph already covers the larger gene set.

## The cap is applied at the entry point

```python
# src/main.py:145-146
num_node, _ = preprocess.get_id_map()
num_node = 9845
```

The computed value is discarded. Every model then receives the literal `9845`
(`main.py:162-300`, twelve `get_config_dict(..., 9845, ...)` calls). No model
sees a larger space regardless of what its features could support.

## Per-model verdict

See `out/architecture_extensibility.tsv`. Summary:

- **extensible now** - NSF4SL, KG4SL, SLGNN. Features already span the full
  gene set; only the cap and the id remapping stand in the way.
- **extensible to 20,398** - PTGNN. Pretraining features for 20,398 genes are
  already on disk; fine-tuning uses a 9,845-row subset.
- **extensible by recomputation** - MGE4SL. Its seven auxiliary graphs are
  rebuilt per fold from a pair table of the 35,913 SynLethDB pairs
  (`utils/mge4sl_utils.py:248-277`, which iterates over training positives), so
  the features are public-database derived and can be recomputed for new genes.
- **transductive only** - DDGCN. `feature_loader` returns `torch.eye(num_node)`,
  so a gene carries no information beyond its own index and its training edges.
  The dimension is free; the generalisation is not.
- **locked at 9,845** - GRSMF, SL2MF, CMFW, SLMGAE, GCATSL. All require dense
  9,845 x 9,845 GO semantic-similarity and PPI matrices.

## Cost of unlocking the locked five

Each GO similarity matrix is (9845, 9845) float64 = 0.78 GB. At 25,259 genes a
single matrix is 5.10 GB and BP+CC+MF together 15.31 GB, before the semantic
similarity is recomputed from GO annotations (the shipped matrices are named
`..._from_r_...`; the repository ships `data/InteGO2.zip`).

## What extension would recover

Against SLKB, with the vocabulary resolved (meta table + `fin_entities.csv` +
HGNC `prev_symbol`):

| | genes | SL pairs scorable |
|---|---|---|
| model space (9,845) | 1,864 of 2,568 (72.6%) | 6,877 of 11,450 (60.1%) |
| full gene space (25,259) | 2,562 of 2,568 (99.8%) | 11,439 of 11,450 (99.9%) |
| recovered | +698 | **+4,562** |

Six symbols resolve nowhere: AC002398.9, CCL15-CCL14, CT47A1, HNRNPCL4, QARS,
USMG5. The first two are not genes; the rest are absent from the benchmark's
25,260-gene set entirely.

## Symbol vocabulary

`meta_table_9845.csv` and `fin_entities.csv` never disagree about an id - of
9,845 meta-table symbols, 9,783 appear verbatim in `fin_entities.csv` with the
same `unified_id` and 0 carry a different one. The remaining 62 are symbols
HGNC renamed after the entity file was built (BMAL1 was ARNTL, ATP5MJ was
C14orf2, SKIC2 was SKIV2L, PALS1 was MPP5). The two files are the same id
space in two vocabulary vintages.

That matters because SLKB gene names come from papers published 2016-2022 and
largely predate the 2019-2021 HGNC renamings. Mapping SLKB through the meta
table alone silently discards genes the models can in fact score:

| vocabulary | symbols | SLKB genes in model space | SLKB pairs in model space |
|---|---|---|---|
| meta table only | 9,845 | 1,822 (71.0%) | 6,394 (55.8%) |
| + `fin_entities` | 25,321 | 1,830 (71.3%) | 6,462 (56.4%) |
| + HGNC `prev_symbol` | 35,529 | 1,864 (72.6%) | 6,877 (60.1%) |

`alias_symbol` is deliberately not used. Adding it doubles the vocabulary to
71,070 symbols and changes the SLKB result by nothing at all, while the
collision guard has to refuse 1,813 conflicting names instead of 103. Only
`prev_symbol`, which records an official rename, is trusted by default.

`slxval.idmap.extend_vocabulary` performs the merge and refuses any name that
is the approved symbol of a different gene or that two entries disagree about.
Spot checks: CARS/CARS1, ATP5A1/ATP5F1A, SKIV2L2/MTREX, FAM208A/TASOR,
SGOL1/SGO1 and C14orf2/ATP5MJ each resolve to one id.
