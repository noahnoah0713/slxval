#!/usr/bin/env python
"""Figure 2: contamination and label reproducibility per study x cell line."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#5a5a5a",
    "axes.labelcolor": "#1a1a1a",
    "text.color": "#1a1a1a",
    "xtick.color": "#5a5a5a",
    "ytick.color": "#5a5a5a",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.frameon": False,
    "figure.dpi": 150,
})

CMAP = plt.get_cmap("RdBu")
GREY = "#9a9a9a"
INK = "#1a1a1a"
MUTED = "#6e6e6e"

SHAPE = {"full": "o", "partial": "s", "sparse": "^"}
SHAPE_LABEL = {
    "full": "full grid ($\\geq$99% of pairs)",
    "partial": "partial grid",
    "sparse": "sparse (<1%)",
}

def design_class(cov: float) -> str:
    if cov >= 0.99:
        return "full"
    if cov >= 0.01:
        return "partial"
    return "sparse"


def read_tsv(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load(audit_path: Path, label_path: Path) -> list[dict]:
    ratio = {}
    for r in read_tsv(label_path):
        v = r["obs_over_chance"]
        if v:
            ratio[(r["study"], r["cell_line"])] = float(v)

    rows = []
    for r in read_tsv(audit_path):
        n_sl = int(r["sl_pairs"])
        if n_sl == 0:
            continue
        key = (r["study"], r["cell_line"])
        rows.append({
            "key": key,
            "study": r["study"],
            "cell_line": r["cell_line"],
            "coverage": float(r["grid_coverage"]),
            "leak": 100.0 * float(r["leak_frac"]),
            "clean": int(r["clean_cv1"]),
            "sl": n_sl,
            "sl_rate": 100.0 * float(r["sl_rate"]),
            "ratio": ratio.get(key),
            "design": design_class(float(r["grid_coverage"])),
        })
    return rows


def size_for(clean: int, vmax: int) -> float:
    return 34.0 + 300.0 * np.sqrt(clean / vmax)


def draw(rows: list[dict], out_stem: Path) -> None:
    vmax = max(r["clean"] for r in rows) or 1
    norm = TwoSlopeNorm(vmin=np.log10(0.4), vcenter=0.0, vmax=np.log10(18.0))
    by = {r["key"]: r for r in rows}

    fig = plt.figure(figsize=(12.6, 5.35))
    axa = fig.add_axes([0.052, 0.135, 0.385, 0.755])
    axb = fig.add_axes([0.545, 0.135, 0.375, 0.755])

    stack = sorted([r for r in rows if r["leak"] >= 99.9],
                   key=lambda r: (r["study"], r["cell_line"]))
    jitter = {}
    if stack:
        xs = np.logspace(np.log10(0.80), np.log10(1.30), len(stack))
        jitter = {r["key"]: x for r, x in zip(stack, xs)}

    def plot_into(ax, xy):
        for r in rows:
            has = r["ratio"] is not None
            x, y = xy(r)
            if x is None:
                continue
            ax.scatter(
                x, y, s=size_for(r["clean"], vmax), marker=SHAPE[r["design"]],
                c=[CMAP(norm(np.log10(r["ratio"])))] if has else ["none"],
                edgecolors=INK if has else GREY,
                linewidths=0.7 if has else 1.0, alpha=0.95, zorder=3,
            )

    def tag(ax, key, text, dx, dy, ha="left", arrow=False, va="center"):
        r = by.get(key)
        if r is None:
            return
        if ax is axa:
            x, y = jitter.get(key, r["coverage"]), r["leak"]
        else:
            x, y = max(r["clean"], 0.6), r["ratio"]
        if y is None:
            return
        kw = dict(textcoords="offset points", xytext=(dx, dy), fontsize=6.9,
                  color=INK, ha=ha, va=va, linespacing=1.3, zorder=6)
        if arrow:
            kw["arrowprops"] = dict(arrowstyle="-", lw=0.6, color="#8a8a8a",
                                    shrinkA=2, shrinkB=4)
        ax.annotate(text, (x, y), **kw)

    axa.axhspan(50, 108, color="#000000", alpha=0.035, lw=0, zorder=0)
    axa.axvspan(1e-4, 1e-2, color="#000000", alpha=0.035, lw=0, zorder=0)
    plot_into(axa, lambda r: (jitter.get(r["key"], r["coverage"]), r["leak"]))

    tag(axa, ("28319113", "A549"),
        "9 strata, every SL pair already in training\n"
        "28319085 · 28319113 · 29251726   (x jittered)",
        0, -26, "center", arrow=True)
    tag(axa, ("30033366", "K562"), "K562 · 30033366", 13, 3)
    tag(axa, ("29452643", "HELA"), "HELA · 29452643", 12, 5)
    tag(axa, ("30033366", "JURKAT"), "JURKAT · 30033366", 13, 2)
    tag(axa, ("29452643", "A549"), "A549 · 29452643", 12, -7)
    tag(axa, ("36060092", "22RV1"), "22RV1 · 36060092", 13, 5)
    tag(axa, ("26864203", "OVCAR8"), "OVCAR8 · 26864203", 13, -6)
    tag(axa, ("33956155", "RPE1"), "RPE1 · 33956155", -14, 6, "right")
    tag(axa, ("33637726", "RPE1"), "33637726\n3 lines", -20, 26, "right", arrow=True)
    tag(axa, ("34469736", "PC9"), "34469736\n2 lines", -20, 24, "right", arrow=True)
    tag(axa, ("34857952", "HSC5"), "34857952\n11-line panel", 30, 18, "left",
        arrow=True)

    axa.text(1.25e-4, 58, "no usable\nnegative class", fontsize=6.8, color=MUTED,
             ha="left", va="center", style="italic", linespacing=1.3)
    axa.text(2.0, 53, "majority already\nmemorised", fontsize=6.8, color=MUTED,
             ha="right", va="bottom", style="italic", linespacing=1.3)

    axa.set_xscale("log")
    axa.set_xlim(1e-4, 3.0)
    axa.set_ylim(-6, 110)
    axa.set_xlabel("combinatorial grid coverage\n(tested pairs / all possible pairs)",
                   linespacing=1.4)
    axa.set_ylabel("exact-pair leakage into SynLethDB training labels")
    axa.set_yticks([0, 25, 50, 75, 100])
    axa.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
    axa.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(
        lambda v, _: f"{v * 100:.2f}%" if v < 0.01 else f"{v * 100:g}%"))
    axa.set_title("a   Screen design versus contamination",
                  loc="left", fontsize=9.5, fontweight="bold", pad=10)

    axb.axhline(1.0, color=INK, lw=0.8, ls="--", zorder=1)
    axb.axvline(100, color=INK, lw=0.8, ls=":", zorder=1)
    axb.axhspan(0.3, 1.0, color="#000000", alpha=0.035, lw=0, zorder=0)
    plot_into(axb, lambda r: (max(r["clean"], 0.6), r["ratio"]))

    tag(axb, ("33956155", "RPE1"), "RPE1 · 33956155", -13, 11, "right")
    tag(axb, ("30033366", "K562"), "K562 · 30033366", -14, 9, "right")
    tag(axb, ("30033366", "JURKAT"), "JURKAT · 30033366", 12, 1)
    tag(axb, ("36060092", "22RV1"), "22RV1 · 36060092", 12, 2)
    tag(axb, ("34857952", "MEWO"), "34857952\n11-line panel", 34, -16, "left",
        arrow=True)
    tag(axb, ("33637726", "A375"), "small full-grid and sparse screens\n"
        "(<50 clean pairs each)", 26, 16, "left", arrow=True)

    axb.text(1.0, 1.09, "chance-level label reproducibility", fontsize=6.8,
             color=MUTED, ha="left", va="bottom", style="italic")

    axb.set_xscale("symlog", linthresh=50, linscale=0.5)
    axb.set_yscale("log")
    axb.set_xlim(-0.6, 9000)
    axb.set_ylim(0.3, 30)
    axb.set_xlabel("clean evaluable SL pairs\n(after removing exactly leaked pairs)",
                   linespacing=1.4)
    axb.set_ylabel("label reproducibility\n(observed / chance-expected Jaccard)",
                   linespacing=1.5)
    axb.set_xticks([0, 50, 100, 200, 1000, 5000])
    axb.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axb.set_yticks([0.5, 1, 2, 5, 10, 20])
    axb.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(
        lambda v, _: f"{v:g}" + ("$\\times$" if v >= 1 else "")))
    axb.set_title("b   Usable evidence versus label robustness",
                  loc="left", fontsize=9.5, fontweight="bold", pad=10)

    for ax in (axa, axb):
        ax.grid(True, which="major", color="#000000", alpha=0.06, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    shape_handles = [
        Line2D([], [], marker=SHAPE[k], ls="none", mfc="#e8e8e8", mec=INK,
               mew=0.7, ms=6.5, label=SHAPE_LABEL[k])
        for k in ("full", "partial", "sparse")
    ] + [Line2D([], [], marker="o", ls="none", mfc="none", mec=GREY, mew=1.0,
                ms=6.5, label="no re-analysis scores in SLKB")]
    axa.legend(handles=shape_handles, loc="upper left",
               bbox_to_anchor=(0.015, 0.995), fontsize=6.9,
               handletextpad=0.6, labelspacing=0.55)

    size_handles = [
        Line2D([], [], marker="o", ls="none", mfc="#e8e8e8", mec=INK, mew=0.7,
               ms=np.sqrt(size_for(v, vmax)), label=f"{v:,}")
        for v in (100, 1000, 3200)
    ]
    axb.legend(handles=size_handles, loc="lower left", bbox_to_anchor=(0.02, 0.025),
               fontsize=6.9, title="clean pairs", title_fontsize=6.9,
               handletextpad=1.0, labelspacing=1.15, borderpad=0.5)

    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
    cax = fig.add_axes([0.952, 0.30, 0.0105, 0.40])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([np.log10(0.5), 0.0, np.log10(3), np.log10(10)])
    cb.set_ticklabels(["0.5$\\times$", "chance", "3$\\times$", "10$\\times$"])
    cb.ax.tick_params(labelsize=6.8, width=0.5, length=2.5)
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor("#5a5a5a")
    cb.set_label("label reproducibility\n(observed / chance Jaccard)",
                 fontsize=6.9, labelpad=5, linespacing=1.4)

    fig.savefig(out_stem.with_suffix(".png"), dpi=400, facecolor="white")
    fig.savefig(out_stem.with_suffix(".pdf"), facecolor="white")
    print(f"{out_stem.with_suffix('.png')}")
    print(f"{out_stem.with_suffix('.pdf')}")


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    base = Path(argv[0]) if argv else Path("out")
    out = Path(argv[1]) if len(argv) > 1 else Path("figures/fig2_audit")
    rows = load(base / "audit_by_stratum.tsv",
                base / "label_sensitivity_strata.tsv")
    print(f"strata plotted: {len(rows)}")
    print(f"with label data: {sum(1 for r in rows if r['ratio'] is not None)}")
    draw(rows, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
