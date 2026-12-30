#!/usr/bin/env python
"""Figure 3: SynLethDB-internal versus external performance, with 95% CIs."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#5a5a5a",
    "xtick.color": "#5a5a5a", "ytick.color": "#5a5a5a",
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.frameon": False,
})

INK, MUTED = "#1a1a1a", "#6e6e6e"
COLORS = {"holdout_1to1": "#2b6cb0", "leaked_1to1": "#7b8794",
          "clean_1to1": "#c05621", "clean_all": "#dd8a4a"}
LABELS = {"holdout_1to1": "SynLethDB holdout",
          "leaked_1to1": "screen SL pairs already in training",
          "clean_1to1": "unseen screen pairs, 1:1 negatives",
          "clean_all": "unseen screen pairs, all negatives"}
PRIMARY = [("k562_30033366", "K562\n30033366"),
           ("jurkat_30033366", "JURKAT\n30033366"),
           ("22rv1_36060092", "22RV1\n36060092")]


def load(path: Path) -> dict:
    out = {}
    with path.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out[(r["stratum"], r["variant"])] = r
    return out


def ci(r):
    a = float(r["AUROC"])
    return a, a - float(r["AUROC_lo"]), float(r["AUROC_hi"]) - a


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    data = load(Path(argv[0]))
    model = argv[1] if len(argv) > 1 else "SL2MF"
    out = Path(argv[2]) if len(argv) > 2 else Path("figures/fig3_external")

    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(11.6, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    groups = [("synlethdb_valid", "SynLethDB\nholdout")] + PRIMARY
    variants = ["holdout_1to1", "leaked_1to1", "clean_1to1", "clean_all"]
    offsets = {"holdout_1to1": 0.0, "leaked_1to1": -0.24,
               "clean_1to1": 0.0, "clean_all": 0.24}
    used = set()
    for gi, (stratum, _) in enumerate(groups):
        for v in variants:
            r = data.get((stratum, v))
            if r is None:
                continue
            a, lo, hi = ci(r)
            x = gi + offsets[v]
            axa.errorbar(x, a, yerr=[[lo], [hi]], fmt="o", ms=6.5,
                         color=COLORS[v], mec="white", mew=0.8,
                         elinewidth=1.4, capsize=0, zorder=3,
                         label=LABELS[v] if v not in used else None)
            used.add(v)
            n = "%s/%s" % (r["n_pos"], r["n_neg"])
            axa.text(x, a + hi + 0.018, n, fontsize=5.6, color=MUTED,
                     ha="center", va="bottom", rotation=90)
    axa.axhline(0.5, color=INK, lw=0.8, ls="--", zorder=1)
    axa.text(-0.55, 0.505, "chance", fontsize=6.8,
             color=MUTED, ha="left", va="bottom", style="italic")
    axa.set_xticks(range(len(groups)))
    axa.set_xticklabels([g[1] for g in groups], linespacing=1.3)
    axa.set_xlim(-0.6, len(groups) - 0.4)
    axa.set_ylim(0.3, 1.08)
    axa.set_ylabel("AUROC (95% bootstrap CI)")
    axa.set_title("a   %s: inside versus outside SynLethDB" % model,
                  loc="left", fontsize=9.5, fontweight="bold", pad=10)
    axa.legend(loc="lower left", fontsize=6.6, handletextpad=0.3,
               borderaxespad=0.3)

    panel = sorted({s for (s, v) in data if s.endswith("_34857952")
                    and v == "clean_1to1"})
    extra = [s for s in ("rpe1_33956155", "hela_34469736", "pc9_34469736",
                         "rpe1_33637726", "mewo_33637726", "a375_33637726",
                         "ovcar8_26864203", "a549_29452643", "hela_29452643")
             if (s, "clean_1to1") in data]
    rows = [s for s in panel] + extra
    rows = sorted(rows, key=lambda s: float(data[(s, "clean_1to1")]["AUROC"]))
    for yi, s in enumerate(rows):
        r = data[(s, "clean_1to1")]
        a, lo, hi = ci(r)
        col = "#c05621" if s.endswith("_34857952") else "#8a5a9e"
        axb.errorbar(a, yi, xerr=[[lo], [hi]], fmt="o", ms=5.5, color=col,
                     mec="white", mew=0.7, elinewidth=1.2, capsize=0, zorder=3)
        cell, study = s.rsplit("_", 1)
        axb.text(1.005, yi, "%s/%s" % (r["n_pos"], r["n_neg"]),
                 transform=axb.get_yaxis_transform(), fontsize=6.0,
                 color=MUTED, va="center")
    axb.set_yticks(range(len(rows)))
    axb.set_yticklabels(["%s · %s" % (s.rsplit("_", 1)[0].upper(),
                                     s.rsplit("_", 1)[1]) for s in rows],
                        fontsize=6.8)
    axb.axvline(0.5, color=INK, lw=0.8, ls="--", zorder=1)
    axb.set_xlim(0.0, 1.0)
    axb.set_xlabel("AUROC on unseen screen pairs, 1:1 negatives (95% CI)")
    axb.set_title("b   Every other stratum with at least 15 unseen SL pairs",
                  loc="left", fontsize=9.5, fontweight="bold", pad=10)
    h = [plt.Line2D([], [], marker="o", ls="none", color="#c05621", ms=5.5,
                    label="34857952 panel (same library, 11 lines)"),
         plt.Line2D([], [], marker="o", ls="none", color="#8a5a9e", ms=5.5,
                    label="other studies")]
    axb.legend(handles=h, loc="upper left", fontsize=6.6)

    for ax in (axa, axb):
        ax.grid(True, color="#000000", alpha=0.06, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    fig.tight_layout(w_pad=3.0)
    fig.savefig(out.with_suffix(".png"), dpi=400, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(out.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
