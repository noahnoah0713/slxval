"""Train/eval contamination audit.

External validation only means something when the evaluation pairs were not
already used to fit the models.  This module quantifies how much of an external
screen is already present in the training labels, at three increasingly strict
levels:

``pair``
    The exact undirected gene pair appears in training.  A model can memorise
    these outright, so they must be removed before headline numbers are quoted.

``gene``
    Neither gene of the pair appears in any training pair.  This is the
    cold-start condition (CV3 in the upstream benchmark) and is the honest test
    of generalisation to unexplored biology.

``hub``
    One gene is shared with training, the other is not (CV2, semi-cold start).

The function also reports the *partner-set overlap* for each shared gene, which
is what distinguishes a gene that is merely present in training from one whose
entire SL neighbourhood is already known.
"""

from __future__ import absolute_import, division, print_function

from collections import defaultdict


def _canon(pairs):
    out = set()
    for a, b in pairs:
        a, b = int(a), int(b)
        if a == b:
            continue
        out.add((a, b) if a < b else (b, a))
    return out


def _neighbours(pairs):
    nb = defaultdict(set)
    for a, b in pairs:
        nb[a].add(b)
        nb[b].add(a)
    return nb


def audit(train_pairs, eval_pairs):
    """Compare an external evaluation set against the training labels.

    Both arguments are iterables of ``(id_a, id_b)``.  Returns a dict with
    summary counts plus the per-stratum pair sets, so the caller can both
    report the numbers and filter the evaluation set.
    """
    train = _canon(train_pairs)
    evalp = _canon(eval_pairs)

    train_genes = set()
    for a, b in train:
        train_genes.add(a)
        train_genes.add(b)

    exact = evalp & train
    remainder = evalp - train

    warm, semi, cold = set(), set(), set()
    for a, b in remainder:
        in_a = a in train_genes
        in_b = b in train_genes
        if in_a and in_b:
            warm.add((a, b))
        elif in_a or in_b:
            semi.add((a, b))
        else:
            cold.add((a, b))

    n_eval = len(evalp)

    def frac(n):
        return (n / float(n_eval)) if n_eval else 0.0

    eval_genes = set()
    for a, b in evalp:
        eval_genes.add(a)
        eval_genes.add(b)

    return {
        "n_train_pairs": len(train),
        "n_train_genes": len(train_genes),
        "n_eval_pairs": n_eval,
        "n_eval_genes": len(eval_genes),
        "n_eval_genes_seen": len(eval_genes & train_genes),
        "gene_overlap_frac": (
            len(eval_genes & train_genes) / float(len(eval_genes))
            if eval_genes
            else 0.0
        ),
        "strata": {
            "exact_pair_leak": {"n": len(exact), "frac": frac(len(exact)), "pairs": exact},
            "warm_cv1": {"n": len(warm), "frac": frac(len(warm)), "pairs": warm},
            "semi_cold_cv2": {"n": len(semi), "frac": frac(len(semi)), "pairs": semi},
            "cold_cv3": {"n": len(cold), "frac": frac(len(cold)), "pairs": cold},
        },
    }


def partner_overlap(train_pairs, eval_pairs, min_degree=1):
    """Per-gene overlap between training and evaluation SL neighbourhoods.

    A gene whose evaluation partners are almost all already known in training
    is not an independent test of that gene, even when the specific pairs are
    novel.  Returns a list of dicts sorted by descending overlap.
    """
    tn = _neighbours(_canon(train_pairs))
    en = _neighbours(_canon(eval_pairs))

    rows = []
    for gene, partners in en.items():
        if len(partners) < min_degree:
            continue
        known = tn.get(gene, set())
        shared = partners & known
        rows.append(
            {
                "gene_id": gene,
                "eval_degree": len(partners),
                "train_degree": len(known),
                "shared_partners": len(shared),
                "overlap_frac": len(shared) / float(len(partners)),
            }
        )
    rows.sort(key=lambda r: (-r["overlap_frac"], -r["eval_degree"]))
    return rows


def filter_eval(eval_pairs, train_pairs, level="exact"):
    """Drop contaminated pairs from an evaluation set.

    ``level='exact'`` removes only memorisable pairs; ``level='cold'`` keeps
    just the fully unseen (CV3) pairs.
    """
    res = audit(train_pairs, eval_pairs)
    strata = res["strata"]
    if level == "exact":
        keep = (
            strata["warm_cv1"]["pairs"]
            | strata["semi_cold_cv2"]["pairs"]
            | strata["cold_cv3"]["pairs"]
        )
    elif level == "semi":
        keep = strata["semi_cold_cv2"]["pairs"] | strata["cold_cv3"]["pairs"]
    elif level == "cold":
        keep = strata["cold_cv3"]["pairs"]
    else:
        raise ValueError("level must be one of: exact, semi, cold")
    return sorted(keep)


def format_report(res, title="contamination audit"):
    """Human-readable summary of an :func:`audit` result."""
    lines = []
    lines.append(title)
    lines.append("=" * len(title))
    lines.append(
        "training: %d pairs over %d genes"
        % (res["n_train_pairs"], res["n_train_genes"])
    )
    lines.append(
        "external: %d pairs over %d genes (%d genes seen in training, %.1f%%)"
        % (
            res["n_eval_pairs"],
            res["n_eval_genes"],
            res["n_eval_genes_seen"],
            100 * res["gene_overlap_frac"],
        )
    )
    lines.append("")
    lines.append("  stratum                  pairs     share")
    order = ["exact_pair_leak", "warm_cv1", "semi_cold_cv2", "cold_cv3"]
    label = {
        "exact_pair_leak": "exact pair already trained",
        "warm_cv1": "both genes seen (CV1)",
        "semi_cold_cv2": "one gene seen (CV2)",
        "cold_cv3": "neither gene seen (CV3)",
    }
    for key in order:
        st = res["strata"][key]
        lines.append(
            "  %-26s %6d   %6.2f%%" % (label[key], st["n"], 100 * st["frac"])
        )
    return "\n".join(lines)
