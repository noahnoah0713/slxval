"""Gene symbol <-> benchmark node-id mapping.

The SL_benchmark harness represents every gene by an integer ``unified_id``.
All external screens must be translated into that id space before they can be
fed to the models, so this module is the single place where symbol
normalisation happens.

Two id spaces exist in the upstream repo and they are NOT interchangeable:

* the knowledge-graph space in ``data/fin_entities.csv`` (0 .. ~54010, mixed
  entity types), and
* the model node space used to index the num_node x num_node adjacency
  matrices (0 .. num_node-1, genes only).

``preprocess.get_id_map()`` builds the second one from ``fin_meta_table.csv``.
That file is not shipped in the GitHub repo (it lives in the Zenodo archive),
so ``load_id_map`` prefers it when present and falls back to
``fin_entities.csv`` otherwise.  ``verify_id_space`` must be run once the real
SL label table is available: it is the check that catches a silent mismatch
between the two spaces, which would otherwise corrupt every downstream result.
"""

from __future__ import absolute_import, print_function

import csv
import os
import re

# Symbols that are not real genes but show up in screen exports.
_CONTROL_PATTERNS = (
    re.compile(r"^(?:non|neg|no)[-_]?target", re.I),
    re.compile(r"^(?:safe|olfr|control|ctrl|nc|scramble|scr)", re.I),
    re.compile(r"^AAVS1$", re.I),
    re.compile(r"^intergenic", re.I),
)


def is_control(symbol):
    """True when *symbol* looks like a screening control rather than a gene."""
    s = (symbol or "").strip()
    if not s:
        return True
    for pat in _CONTROL_PATTERNS:
        if pat.search(s):
            return True
    return False


def normalise_symbol(symbol):
    """Light-touch normalisation: strip whitespace, upper-case, drop suffixes.

    Deliberately conservative.  Aggressive alias resolution belongs in a
    dedicated HGNC pass, not here, because silently merging two symbols would
    inflate the apparent overlap between training and evaluation sets.
    """
    if symbol is None:
        return ""
    s = str(symbol).strip()
    if not s:
        return ""
    # "BRCA1 (672)" or "BRCA1_sg3" -> "BRCA1"
    s = re.sub(r"\s*\(\d+\)\s*$", "", s)
    s = re.sub(r"_sg\d+$", "", s, flags=re.I)
    return s.upper()


def load_id_map(repo_data_dir, meta_table=None):
    """Return ``(symbol -> unified_id, num_node, source)``.

    Parameters
    ----------
    repo_data_dir : str
        The ``data/`` directory of a SL_benchmark checkout.
    meta_table : str, optional
        Explicit path to ``fin_meta_table.csv``.  When omitted the function
        looks for it inside *repo_data_dir* and then falls back to
        ``fin_entities.csv``.
    """
    candidates = []
    if meta_table:
        candidates.append(meta_table)
    candidates.append(os.path.join(repo_data_dir, "fin_meta_table.csv"))

    for path in candidates:
        if path and os.path.exists(path):
            mapping = _read_meta_table(path)
            if mapping:
                return mapping, max(mapping.values()) + 1, path

    fallback = os.path.join(repo_data_dir, "fin_entities.csv")
    if not os.path.exists(fallback):
        raise IOError(
            "no id source found; expected fin_meta_table.csv or "
            "fin_entities.csv under %s" % repo_data_dir
        )
    mapping = _read_entities(fallback)
    return mapping, max(mapping.values()) + 1, fallback


def _read_meta_table(path):
    mapping = {}
    with open(path, "r") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return {}
        if "symbol" not in reader.fieldnames or "unified_id" not in reader.fieldnames:
            return {}
        for row in reader:
            sym = normalise_symbol(row.get("symbol"))
            if not sym:
                continue
            try:
                mapping[sym] = int(row["unified_id"])
            except (TypeError, ValueError):
                continue
    return mapping


def _read_entities(path):
    mapping = {}
    with open(path, "r") as fh:
        for row in csv.DictReader(fh):
            if row.get("entity_type_name") != "Gene":
                continue
            sym = normalise_symbol(row.get("entity_name"))
            if not sym:
                continue
            try:
                uid = int(row["unified_id"])
            except (TypeError, ValueError):
                continue
            # Keep the lowest id for duplicated symbols so the choice is
            # deterministic across runs.
            if sym not in mapping or uid < mapping[sym]:
                mapping[sym] = uid
    return mapping


def verify_id_space(id_map, sl_pairs, num_node):
    """Sanity-check that *id_map* indexes the same space as the SL labels.

    *sl_pairs* is an iterable of ``(unified_id_A, unified_id_B)`` taken from the
    training label table.  Returns a dict of findings; an empty ``problems``
    list means the mapping is safe to use.
    """
    ids_in_labels = set()
    for a, b in sl_pairs:
        ids_in_labels.add(int(a))
        ids_in_labels.add(int(b))

    mapped_ids = set(id_map.values())
    problems = []

    if ids_in_labels and max(ids_in_labels) >= num_node:
        problems.append(
            "label ids reach %d but num_node is %d"
            % (max(ids_in_labels), num_node)
        )

    missing = ids_in_labels - mapped_ids
    if missing:
        problems.append(
            "%d label ids absent from the symbol map (e.g. %s)"
            % (len(missing), sorted(missing)[:5])
        )

    coverage = 0.0
    if ids_in_labels:
        coverage = 1.0 - (len(missing) / float(len(ids_in_labels)))

    return {
        "n_label_ids": len(ids_in_labels),
        "n_mapped_symbols": len(id_map),
        "max_label_id": max(ids_in_labels) if ids_in_labels else None,
        "num_node": num_node,
        "coverage": coverage,
        "problems": problems,
    }


def map_pairs(pairs, id_map, drop_controls=True):
    """Translate symbol pairs to id pairs.

    Returns ``(mapped, unmapped)`` where *mapped* is a list of
    ``(lo_id, hi_id)`` tuples with ids sorted so each undirected pair has one
    canonical representation, and *unmapped* is a list of the input pairs that
    could not be translated.
    """
    mapped = []
    unmapped = []
    for a, b in pairs:
        sa, sb = normalise_symbol(a), normalise_symbol(b)
        if drop_controls and (is_control(sa) or is_control(sb)):
            unmapped.append((a, b, "control"))
            continue
        if sa == sb:
            unmapped.append((a, b, "self_pair"))
            continue
        ia, ib = id_map.get(sa), id_map.get(sb)
        if ia is None or ib is None:
            reason = "unmapped_%s" % (
                "both" if ia is None and ib is None else ("A" if ia is None else "B")
            )
            unmapped.append((a, b, reason))
            continue
        mapped.append((ia, ib) if ia < ib else (ib, ia))
    return mapped, unmapped


def load_entity_aliases(path):
    """``symbol -> unified_id`` for every Gene row of ``fin_entities.csv``.

    That file names the same unified ids as the meta table but uses an older
    HGNC vocabulary, so it resolves symbols the meta table renamed.  A symbol
    carrying several ids is dropped rather than guessed at.
    """
    import csv as _csv

    by_symbol = {}
    ambiguous = set()
    with open(path) as fh:
        for row in _csv.DictReader(fh):
            if row.get("entity_type_name") != "Gene":
                continue
            symbol = normalise_symbol(row["entity_name"])
            uid = int(row["unified_id"])
            if symbol in by_symbol and by_symbol[symbol] != uid:
                ambiguous.add(symbol)
            by_symbol[symbol] = uid
    for symbol in ambiguous:
        by_symbol.pop(symbol, None)
    return by_symbol, sorted(ambiguous)


def load_hgnc_aliases(path, id_map, meta_rows=None, fields=("prev_symbol",)):
    """Resolve renamed symbols onto ids already in ``id_map``.

    ``path`` is HGNC's ``hgnc_complete_set.txt``.  With ``meta_rows`` the join
    runs on ``hgnc_id`` and ``entrez_id``, which survives renaming in both
    directions; otherwise it falls back to the approved symbol.

    ``fields`` defaults to ``prev_symbol`` alone, which records an official
    rename.  ``alias_symbol`` holds informal synonyms that are frequently
    shared between genes, so it is opt-in.  Either way a name that is the
    approved symbol of some other gene is refused, as is a name two entries
    disagree about.
    """
    import csv as _csv

    by_hgnc, by_entrez = {}, {}
    if meta_rows:
        for row in meta_rows:
            uid = int(row["unified_id"])
            hgnc = (row.get("hgnc_id") or "").strip()
            entrez = (row.get("entrez_id") or "").strip()
            if hgnc and hgnc.lower() not in ("nan", "none"):
                by_hgnc[hgnc if hgnc.startswith("HGNC:") else "HGNC:" + hgnc] = uid
            if entrez and entrez.lower() not in ("nan", "none"):
                by_entrez[entrez.split(".")[0]] = uid

    rows = list(_csv.DictReader(open(path), delimiter="\t"))
    approved = set()
    for row in rows:
        symbol = normalise_symbol(row.get("symbol", ""))
        if symbol:
            approved.add(symbol)

    added, refused = {}, {"is_other_approved": 0, "conflicting": 0}
    for row in rows:
        uid = None
        hgnc = (row.get("hgnc_id") or "").strip()
        entrez = (row.get("entrez_id") or "").strip().split(".")[0]
        if hgnc and hgnc in by_hgnc:
            uid = by_hgnc[hgnc]
        elif entrez and entrez in by_entrez:
            uid = by_entrez[entrez]
        else:
            uid = id_map.get(normalise_symbol(row.get("symbol", "")))
        if uid is None:
            continue
        for field in fields:
            for name in (row.get(field) or "").split("|"):
                symbol = normalise_symbol(name)
                if not symbol or symbol in id_map:
                    continue
                if symbol in approved:
                    refused["is_other_approved"] += 1
                    added[symbol] = None
                    continue
                if added.get(symbol, uid) != uid:
                    refused["conflicting"] += 1
                    added[symbol] = None
                else:
                    added[symbol] = uid
    return {k: v for k, v in added.items() if v is not None}, refused


def read_meta_rows(path):
    import csv as _csv

    with open(path) as fh:
        return list(_csv.DictReader(fh))


def extend_vocabulary(id_map, entities=None, hgnc=None, meta_table=None,
                      hgnc_fields=("prev_symbol",)):
    """Merge alias vocabularies into ``id_map``; existing entries always win."""
    merged = dict(id_map)
    report = {"base": len(id_map), "from_entities": 0, "from_hgnc": 0,
              "ambiguous_entities": []}

    if entities and os.path.exists(entities):
        alias, ambiguous = load_entity_aliases(entities)
        report["ambiguous_entities"] = ambiguous
        for symbol, uid in alias.items():
            if symbol not in merged:
                merged[symbol] = uid
                report["from_entities"] += 1

    if hgnc and os.path.exists(hgnc):
        meta_rows = read_meta_rows(meta_table) if meta_table else None
        alias, refused = load_hgnc_aliases(hgnc, merged, meta_rows, hgnc_fields)
        report["hgnc_fields"] = list(hgnc_fields)
        report["hgnc_refused"] = refused
        for symbol, uid in alias.items():
            if symbol not in merged:
                merged[symbol] = uid
                report["from_hgnc"] += 1

    report["total"] = len(merged)
    return merged, report
