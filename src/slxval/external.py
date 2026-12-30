"""Turn an external CRISPR screen into a SL_benchmark independent test set.

The harness loads independent test data from a pickle holding
``(pos_samples, neg_samples)``, where each side is a 4-element list::

    [graph_train_kfold, graph_test_kfold, train_kfold, test_kfold]

``graph_*`` entries are ``scipy.sparse`` adjacency matrices built by
``preprocess.sparse_matrix_from_adj``; ``train_kfold`` / ``test_kfold`` are
numpy arrays of ``[id_a, id_b]`` rows.  Each list holds one entry per fold.

For external validation the training folds stay on the in-house labels and
every test fold is replaced by the external screen, so all five folds are
scored against the same held-out biology.

IMPORTANT: write the pickle from inside the ``SLBench`` conda environment.
scipy sparse matrices do not round-trip reliably between distant scipy
versions, and the harness unpickles with scipy 1.x under Python 3.7.
"""

from __future__ import absolute_import, division, print_function

import csv
import os
import pickle

import numpy as np
import scipy.sparse as sp


def sparse_matrix_from_adj(adj, num_node):
    """Symmetric CSR adjacency, matching ``preprocess.sparse_matrix_from_adj``."""
    adj = np.asarray(adj, dtype=int).reshape(-1, 2)
    if adj.size == 0:
        return sp.csr_matrix((num_node, num_node), dtype=float)
    rows = np.concatenate([adj[:, 0], adj[:, 1]])
    cols = np.concatenate([adj[:, 1], adj[:, 0]])
    data = np.ones(len(rows), dtype=float)
    mat = sp.coo_matrix((data, (rows, cols)), shape=(num_node, num_node))
    mat.sum_duplicates()
    mat.data[:] = 1.0
    return mat.tocsr()


def read_pair_table(path, gene_a=None, gene_b=None, label=None,
                    score=None, cell_line=None, delimiter=None):
    """Read a screen export into ``(records, columns)``.

    *records* are dicts with keys ``gene_a``, ``gene_b`` and, when available,
    ``label``, ``score`` and ``cell_line``.  Column names are auto-detected
    when not supplied, which keeps the loader usable across SLKB exports,
    supplementary tables and ENA-derived summaries without bespoke parsers.
    """
    if delimiter is None:
        delimiter = "\t" if path.lower().endswith((".tsv", ".txt")) else ","

    with open(path, "r") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        cols = reader.fieldnames or []
        lowered = {c.lower().strip(): c for c in cols}

        def pick(explicit, options):
            if explicit:
                if explicit not in cols:
                    raise KeyError("column %r not in %s" % (explicit, cols))
                return explicit
            for opt in options:
                if opt in lowered:
                    return lowered[opt]
            return None

        ca = pick(gene_a, ["gene_a", "gene1", "genea", "gene_1", "symbol_a",
                           "gene_a_symbol", "target1", "gene_x"])
        cb = pick(gene_b, ["gene_b", "gene2", "geneb", "gene_2", "symbol_b",
                           "gene_b_symbol", "target2", "gene_y"])
        cl = pick(label, ["label", "sl_label", "is_sl", "class", "hit",
                          "sl_status", "call"])
        cs = pick(score, ["score", "sl_score", "gi_score", "gemini_score",
                          "horlbeck_score", "median_b_score", "zdlfc",
                          "statistic_score"])
        cc = pick(cell_line, ["cell_line", "cell_line_name", "cellline",
                              "cell", "model"])

        if ca is None or cb is None:
            raise KeyError(
                "could not find gene columns in %s; pass gene_a/gene_b "
                "explicitly" % (cols,)
            )

        records = []
        for row in reader:
            rec = {"gene_a": row.get(ca), "gene_b": row.get(cb)}
            if cl:
                rec["label"] = row.get(cl)
            if cs:
                rec["score"] = _to_float(row.get(cs))
            if cc:
                rec["cell_line"] = row.get(cc)
            records.append(rec)

    return records, {"gene_a": ca, "gene_b": cb, "label": cl,
                     "score": cs, "cell_line": cc}


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


TRUE_TOKENS = {"1", "true", "yes", "sl", "positive", "pos", "hit",
               "synthetic_lethal", "synthetic lethal"}
FALSE_TOKENS = {"0", "false", "no", "non_sl", "non-sl", "negative", "neg",
                "not_sl", "nonsl"}


def split_labels(records, score_threshold=None, score_direction="less"):
    """Split records into positive and negative symbol pairs.

    Uses an explicit label column when present.  Otherwise a *score_threshold*
    must be given: ``score_direction='less'`` treats scores below the threshold
    as synthetic lethal, which is the usual convention for genetic-interaction
    scores where negative means stronger-than-expected depletion.
    """
    pos, neg, skipped = [], [], []
    for rec in records:
        pair = (rec.get("gene_a"), rec.get("gene_b"))
        raw = rec.get("label")
        if raw is not None and str(raw).strip() != "":
            token = str(raw).strip().lower()
            if token in TRUE_TOKENS:
                pos.append(pair)
            elif token in FALSE_TOKENS:
                neg.append(pair)
            else:
                skipped.append((pair, "unparsed_label:%s" % token))
            continue

        if score_threshold is None:
            skipped.append((pair, "no_label_no_threshold"))
            continue

        sc = rec.get("score")
        if sc is None:
            skipped.append((pair, "missing_score"))
            continue

        is_pos = sc < score_threshold if score_direction == "less" else sc > score_threshold
        (pos if is_pos else neg).append(pair)

    return pos, neg, skipped


def resolve_id_space(train_pairs, eval_pairs, mode="union"):
    """Decide the node space the adjacency matrices will span.

    Every model in the harness indexes a ``num_node x num_node`` matrix, so a
    gene that falls outside that space cannot be scored at all.  This is a real
    constraint of the architectures, not a packaging detail: matrix
    factorisation methods have no representation for a gene absent from the
    training adjacency, which caps how much genuine cold-start evaluation is
    even possible.

    ``mode='union'``
        Extend the space to cover both sets.  Preserves cold-start pairs but
        requires every auxiliary feature matrix (KG, GO, PPI) to cover the new
        ids as well.
    ``mode='train'``
        Keep the training space and drop evaluation pairs that fall outside it.
        Always runnable, but discards exactly the pairs that test
        generalisation hardest.

    Returns ``(num_node, kept_eval, dropped_eval, info)``.
    """
    train_ids = set()
    for a, b in train_pairs:
        train_ids.add(int(a))
        train_ids.add(int(b))
    eval_ids = set()
    for a, b in eval_pairs:
        eval_ids.add(int(a))
        eval_ids.add(int(b))

    train_max = max(train_ids) + 1 if train_ids else 0
    outside = eval_ids - train_ids

    if mode == "union":
        all_ids = train_ids | eval_ids
        num_node = (max(all_ids) + 1) if all_ids else 0
        kept, dropped = list(eval_pairs), []
    elif mode == "train":
        num_node = train_max
        kept, dropped = [], []
        for a, b in eval_pairs:
            if int(a) in train_ids and int(b) in train_ids:
                kept.append((a, b))
            else:
                dropped.append((a, b))
    else:
        raise ValueError("mode must be 'union' or 'train'")

    info = {
        "mode": mode,
        "num_node": num_node,
        "train_num_node": train_max,
        "n_eval_genes": len(eval_ids),
        "n_eval_genes_outside_train": len(outside),
        "n_eval_pairs_in": len(list(eval_pairs)),
        "n_eval_pairs_kept": len(kept),
        "n_eval_pairs_dropped": len(dropped),
    }
    return num_node, kept, dropped, info


def sample_negatives(positive_pairs, num_node, n_negatives, seed=123,
                     exclude=()):
    """Draw random non-SL pairs, mirroring the upstream ``NSM_Rand`` strategy.

    Only used for the *training* side when the caller has no curated negatives.
    Evaluation negatives should always come from the screen itself: random
    pairs are assumed non-lethal, and that assumption is exactly what an
    external validation is supposed to avoid making.
    """
    rng = np.random.RandomState(seed)
    banned = set()
    for a, b in positive_pairs:
        a, b = int(a), int(b)
        banned.add((a, b) if a < b else (b, a))
    for a, b in exclude:
        a, b = int(a), int(b)
        banned.add((a, b) if a < b else (b, a))

    genes = sorted({int(g) for pair in positive_pairs for g in pair})
    if len(genes) < 2 or n_negatives <= 0:
        return []

    out = set()
    max_attempts = max(n_negatives * 50, 10000)
    attempts = 0
    while len(out) < n_negatives and attempts < max_attempts:
        attempts += 1
        a = genes[rng.randint(len(genes))]
        b = genes[rng.randint(len(genes))]
        if a == b:
            continue
        pair = (a, b) if a < b else (b, a)
        if pair in banned or pair in out:
            continue
        out.add(pair)
    return sorted(out)


def split_train_valid(pairs, valid_frac=0.1, seed=123):
    """Hold out part of the in-house labels for model selection.

    Validation must stay on in-house data. If a model is tuned against the
    external screen, the screen is no longer external and the headline number
    is meaningless. This is the one place where that rule is enforced.
    """
    arr = np.asarray(sorted(set(map(tuple, pairs))), dtype=int).reshape(-1, 2)
    if len(arr) == 0:
        return arr, arr
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(arr))
    n_valid = max(1, int(round(len(arr) * valid_frac))) if valid_frac > 0 else 0
    valid_idx, train_idx = order[:n_valid], order[n_valid:]
    return arr[np.sort(train_idx)], arr[np.sort(valid_idx)]


def build_indep_pickle(train_pos, train_neg, eval_pos, eval_neg,
                       num_node, kfold=5, valid_pos=None, valid_neg=None):
    """Assemble the ``(pos_samples, neg_samples)`` structure the harness loads.

    With ``--indep_test`` the trainers unpack six elements::

        graph_train, _, _, arr_train, arr_valid, arr_test = pos_samples

    so the layout is ``[graph_train, graph_valid, graph_test, arr_train,
    arr_valid, arr_test]``. Indices 1 and 2 are discarded by every trainer
    checked so far, but they are populated anyway so the file is
    indistinguishable from the ones shipped with the benchmark.

    ``graph_train`` is built from the training pairs alone. Letting validation
    or evaluation pairs into that adjacency would hand the graph models the
    answer through the message-passing step, which is the subtlest way this
    experiment could silently fail.
    """
    def prep(x):
        return np.asarray(sorted(set(map(tuple, x))), dtype=int).reshape(-1, 2)

    train_pos, train_neg = prep(train_pos), prep(train_neg)
    eval_pos, eval_neg = prep(eval_pos), prep(eval_neg)
    valid_pos = prep(valid_pos if valid_pos is not None else [])
    valid_neg = prep(valid_neg if valid_neg is not None else [])

    named = (("train_pos", train_pos), ("train_neg", train_neg),
             ("valid_pos", valid_pos), ("valid_neg", valid_neg),
             ("eval_pos", eval_pos), ("eval_neg", eval_neg))
    for name, arr in named:
        if arr.size and arr.max() >= num_node:
            raise ValueError(
                "%s contains id %d >= num_node %d; call resolve_id_space first"
                % (name, arr.max(), num_node)
            )

    def leak(a, b):
        sa = {tuple(r) for r in a}
        sb = {tuple(r) for r in b}
        return sa & sb

    for a_name, a, b_name, b in (("train_pos", train_pos, "valid_pos", valid_pos),
                                 ("train_pos", train_pos, "eval_pos", eval_pos),
                                 ("valid_pos", valid_pos, "eval_pos", eval_pos)):
        shared = leak(a, b)
        if shared:
            raise ValueError(
                "%d pair(s) appear in both %s and %s, e.g. %s"
                % (len(shared), a_name, b_name, sorted(shared)[:3])
            )

    def fold_lists(train_arr, valid_arr, eval_arr):
        g_train = [sparse_matrix_from_adj(train_arr, num_node) for _ in range(kfold)]
        g_valid = [sparse_matrix_from_adj(valid_arr, num_node) for _ in range(kfold)]
        g_test = [sparse_matrix_from_adj(eval_arr, num_node) for _ in range(kfold)]
        a_train = [train_arr.copy() for _ in range(kfold)]
        a_valid = [valid_arr.copy() for _ in range(kfold)]
        a_test = [eval_arr.copy() for _ in range(kfold)]
        return [g_train, g_valid, g_test, a_train, a_valid, a_test]

    return (fold_lists(train_pos, valid_pos, eval_pos),
            fold_lists(train_neg, valid_neg, eval_neg))


def write_indep_pickle(path, pos_samples, neg_samples, protocol=4):
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.isdir(directory):
        os.makedirs(directory)
    with open(path, "wb") as fh:
        pickle.dump((pos_samples, neg_samples), fh, protocol=protocol)
    return path


def expected_pickle_name(xtimes, cell_line, negative_strategy="Random",
                         division_strategy="CV1"):
    """Filename the harness will look for under ``data/data_split/``.

    Mirrors the ``suf`` logic in ``preprocess.get_kfold_data_pos_neg``.  Note
    that only the cell lines hard-coded upstream (k562, a549, 293t, hela,
    merged) are recognised; anything else needs the one-line patch described
    in the project README.
    """
    suf = "_cell_%s" % cell_line if cell_line else ""
    if negative_strategy == "Exp":
        return "%s_%d_Exp%s.pkl" % (division_strategy, xtimes, suf)
    return "%s_%d%s.pkl" % (division_strategy, xtimes, suf)
