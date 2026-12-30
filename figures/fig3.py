"""Figure 3: the same reading on screens the training database never saw."""

import collections
import csv
import os
import statistics as st
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import style as S

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("SLXVAL_RESULTS", HERE.parent / "results"))
OUT = Path(os.environ.get("SLXVAL_FIGOUT", HERE / "out"))

MARGIN = 0.05
FRACTION = "0.050000"

SETS = [("external/harle_study_meta_meta.tsv", "Harle"),
        ("external/spidr_mis_study_meta_meta.tsv", "SPIDR, mis-split"),
        ("external/spidr_study_meta_meta.tsv", "SPIDR")]


def rd(p):
    with open(RES / p) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def diffs(path):
    return {r["model"]: float(r["pooled"]) for r in rd(path)
            if r["analysis"] == "matched" and r["quantity"] == "diff_vs_base"}


def fmt(x):
    return ("%.2f" % x).replace("-", S.MINUS)


A_PANEL = []


def main():
    S.apply()

    slkb = diffs("main/sens_main_meta.tsv")
    ext = [(lab, diffs(p)) for p, lab in SETS]

    top = collections.defaultdict(list)
    for r in rd("external/slkb_topk_vs_degree.tsv"):
        if (r["fraction"] == FRACTION and r["selection"] == "matched"
                and r["predictor"] != "DEG"):
            top[r["predictor"]].append(float(r["precision_diff"]))
    order = sorted(top, key=lambda k: st.median(top[k]))
    n_strata = len(next(iter(top.values())))

    fig = plt.figure(figsize=(S.WIDTH, 128 * S.MM))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 0.86],
                  height_ratios=[0.52, 1.0], wspace=0.52, hspace=0.46,
                  left=0.195, right=0.995, top=0.935, bottom=0.075)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # -- a: every predictor on each independent screen ---------------------
    rng = np.random.default_rng(11)
    band = (-0.48, len(ext) - 0.52)
    ax_a.fill_betweenx(band, -MARGIN, MARGIN, color=S.FILL[0], lw=0, zorder=0)
    for e in (-MARGIN, MARGIN):
        ax_a.plot([e, e], band, color=S.EDGE, lw=S.LW_AXIS, zorder=0)
    ax_a.plot([0, 0], band, color=S.INK, ls=(0, (2, 2)), lw=S.LW_AXIS,
              zorder=S.Z_REF)
    for i, (lab, d) in enumerate(ext):
        vals = [d[k] for k in sorted(d)]
        ys = i + rng.uniform(-0.26, 0.26, len(vals))
        for (k, v), y in zip(sorted(d.items()), ys):
            ax_a.scatter([v], [y], s=12, c=S.CALC, marker=S.marker_of(k),
                         lw=0.45, edgecolors="#FFFFFF", zorder=S.Z_SUM)
        ax_a.plot([st.median(vals)] * 2, [i - 0.40, i + 0.40], color=S.INK,
                  lw=1.6, solid_capstyle="butt", zorder=S.Z_HI + 1)
    ax_a.set_yticks(range(len(ext)))
    ax_a.set_yticklabels([lab for lab, _ in ext], fontsize=S.TICK,
                         color=S.INK)
    ax_a.spines["left"].set_visible(False)
    _, pad_a = S.left_align_ylabels(ax_a)
    ax_a.set_ylim(-1.68, len(ext) - 0.30)
    ax_a.set_xlim(-0.075, 0.215)
    ax_a.set_xticks([0.0, 0.1, 0.2])
    ax_a.set_xticklabels([fmt(v) for v in (0.0, 0.1, 0.2)])
    ax_a.set_xlabel("\u0394AUROC  (predictor " + S.MINUS + " degree baseline)")
    ax_a.text(-0.073, -0.75, "equivalence margin, \u00b10.05",
              fontsize=S.NOTE, color=S.MUT, ha="left", va="center")
    ax_a.text(0.212, len(ext) - 0.50, "tick: median of the 17",
              fontsize=S.NOTE, color=S.MUT, ha="right", va="center")
    for dy, mk, lab in ((0.0, "D", "computed here"),
                        (-0.45, "o", "published predictor")):
        ax_a.scatter([0.118], [-0.75 + dy], s=12, c=S.CALC,
                     marker=mk, lw=0, zorder=S.Z_HI)
        ax_a.text(0.128, -0.75 + dy, lab, fontsize=S.NOTE,
                  color=S.MUT, ha="left", va="center")
    A_PANEL.append(("a", "The cheap controls clear the margin; the predictors rarely do"))

    # -- b: do two screens put them in the same order? --------------------
    spidr = dict(ext[-1][1])
    keys = [k for k in sorted(spidr) if k in slkb]
    rank_a = {k: i + 1 for i, k in
              enumerate(sorted(keys, key=lambda k: -slkb[k]))}
    rank_b = {k: i + 1 for i, k in
              enumerate(sorted(keys, key=lambda k: -spidr[k]))}
    n = len(keys)
    ra = [rank_a[k] for k in keys]
    rb = [rank_b[k] for k in keys]
    mra, mrb = sum(ra) / n, sum(rb) / n
    rho = (sum((x - mra) * (y - mrb) for x, y in zip(ra, rb))
           / ((sum((x - mra) ** 2 for x in ra)
               * sum((y - mrb) ** 2 for y in rb)) ** 0.5))

    ax_b.plot([0.5, n + 0.5], [0.5, n + 0.5], color=S.MUT2, ls=(0, (2, 2)),
              lw=S.LW_AXIS, zorder=S.Z_REF)
    for k in keys:
        ax_b.scatter([rank_a[k]], [rank_b[k]], s=S.size_of(k, base=14.0),
                     c=S.CALC, marker=S.marker_of(k), lw=0.5,
                     edgecolors="#FFFFFF", zorder=S.Z_HI)
    ax_b.set_xlim(0.3, n + 0.7)
    ax_b.set_ylim(0.3, n + 0.7)
    ax_b.set_xticks([1, 5, 10, 15])
    ax_b.set_yticks([1, 5, 10, 15])
    ax_b.set_xlabel("Rank on the 8 matched screens")
    ax_b.set_ylabel("Rank on SPIDR")
    ax_b.text(0.0, 1.025, "rank 1 = largest \u0394AUROC",
              transform=ax_b.transAxes, fontsize=S.NOTE, color=S.MUT,
              ha="left", va="bottom")
    ax_b.text(1.0, 1.025, "Spearman rho = %.2f" % rho,
              transform=ax_b.transAxes, fontsize=S.NOTE, color=S.INK,
              ha="right", va="bottom")
    ax_b.text(0.965, 0.035, "dashed: the same order",
              transform=ax_b.transAxes, fontsize=S.NOTE, color=S.MUT,
              ha="right", va="bottom")
    S.panel(ax_b, "b", "The order does not carry across",
            x=S.tight_left_x(ax_b))

    # -- c: what the top of each ranking actually buys ---------------------
    ax_c.set_axisbelow(True)
    ax_c.axvline(0, color=S.INK, ls=(0, (2, 2)), lw=S.LW_AXIS, zorder=S.Z_REF)
    meds = [st.median(top[k]) for k in order]
    for i, k in enumerate(order):
        v = np.asarray(top[k])
        ax_c.scatter(v, i + rng.uniform(-0.19, 0.19, len(v)), s=5.0,
                     c=S.FILL[4], marker="o", lw=0, zorder=S.Z_CTX)
        m = st.median(v)
        ax_c.plot([np.quantile(v, 0.25), np.quantile(v, 0.75)], [i, i],
                  color=S.RAMP[round(i / (len(order) - 1)
                                     * (len(S.RAMP) - 1))], lw=2.4,
                  solid_capstyle="round", zorder=S.Z_SUM)
        ax_c.scatter([m], [i], s=15, c=S.INK, lw=0.5,
                     edgecolors="#FFFFFF", zorder=S.Z_HI)
    ax_c.set_yticks(range(len(order)))
    ax_c.set_yticklabels([S.label_of(k) for k in order], fontsize=S.TICK,
                         color=S.INK)
    ax_c.spines["left"].set_visible(False)
    _, pad_c = S.left_align_ylabels(ax_c)
    pad = max(pad_a, pad_c)
    x_a, _ = S.left_align_ylabels(ax_a, pad_pt=pad)
    x_c, _ = S.left_align_ylabels(ax_c, pad_pt=pad)
    ax_c.set_ylim(-1.4, len(order) - 0.4)
    ax_c.set_xlim(-0.285, 0.285)
    ax_c.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    ax_c.set_xticklabels([fmt(v) for v in (-0.2, -0.1, 0.0, 0.1, 0.2)])
    ax_c.set_xlabel("Precision in the top 5%, minus the degree baseline")
    ax_c.text(-0.28, -0.95, "grey dots: the %d strata" % n_strata,
              fontsize=S.NOTE, color=S.MUT, ha="left", va="center")
    ax_c.text(0.28, -0.95, "bar: middle half     mark: median",
              fontsize=S.NOTE, color=S.MUT, ha="right", va="center")
    S.panel(ax_a, *A_PANEL[0], x=x_a)
    S.panel(ax_c, "c", "Screens differ more than predictors do",
            x=x_c)

    S.align_xlabels_bottom(fig, [ax_a, ax_b])
    S.save(fig, OUT, "Fig3_independent_screens")
    plt.close(fig)
    print("a=%d sets  b=%d points  c=%d predictors x %d strata"
          % (len(ext), len(spidr), len(order), n_strata))


if __name__ == "__main__":
    main()
