set -e
SL="$HOME/mnt/SL"
P="$SL/data/Benchmarking Machine Learning Methods for Synthetic Lethality Prediction in Cancer/data/preprocessed_data"
B="$SL/kaggle_upload/slxval_repro"
if [ -e "$B" ]; then echo "$B exists; move it away first"; exit 1; fi
mkdir -p "$B/data_small" "$B/data_raw" "$B/SL_benchmark/src" "$B/slxval"
cp -p "$P/human_sl_6460.csv" "$P/human_sl_9845.csv" "$P/meta_table_9845.csv" \
      "$P/wo_compt/all_uni_id_cut.npy" "$P/ppi_sparse_upper_matrix_without_sl_relation_9845.npz" \
      "$P/nsf4sl_data/entities.tsv" "$P/kg_TransE_l2_entity.npy" "$P/fin_kg_wo_sl_9845.csv" \
      "$P/mge4sl_processed_data.csv" "$B/data_small/"
cp -p "$SL/data/slkb/SLKB_original_scores.csv" "$SL/data/slkb/SLKB_calculated_scores.csv" \
      "$SL/data/hgnc/hgnc_complete_set.txt" "$SL/SL_benchmark/data/fin_entities.csv" "$B/data_raw/"
(cd "$SL/SL_benchmark/src" && tar cf - --exclude=__pycache__ --exclude=.DS_Store --exclude='*.pyc' .) | (cd "$B/SL_benchmark/src" && tar xf -)
(cd "$SL/slxval" && tar cf - --exclude=__pycache__ --exclude=.DS_Store --exclude='*.pyc' *.py slxval compat) | (cd "$B/slxval" && tar xf -)
du -sh "$B"
