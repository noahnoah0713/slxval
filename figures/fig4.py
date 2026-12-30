"""Figure 4: what the reading does not depend on."""

import csv
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import style as S

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("SLXVAL_RESULTS", HERE.parent / "results"))
OUT = Path(os.environ.get("SLXVAL_FIGOUT", HERE / "out"))

MARGIN = 0.05
MARGINS = [("stats/equivalence17_m002.tsv", "0.02"),
           ("stats/equivalence17.tsv", "0.05"),
           ("stats/equivalence17_m010.tsv", "0.10")]
SCHEMES = [("matching/match_sum_5_meta.tsv", "5"),
           ("matching/match_sum_10_meta.tsv", "10"),
           ("matching/match_sum_40_meta.tsv", "40"),
           ("matching/match_joint_4_meta.tsv", "4\u00d74"),
           ("matching/match_joint_6_meta.tsv", "6\u00d76")]
COL = [0.272, 0.310, 0.348]       # where the verdict columns sit


def rd(p):
    with open(RES / p) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def diffs(path):
    return {r["model"]: float(r["pooled"]) for r in rd(path)
            if r["analysis"] == "matched" and r["quantity"] == "diff_vs_base"}


def fmt(x):
    return ("%.2f" % x).replace("-", S.MINUS)


def main():
    S.apply()

    eq = {}
    for path, lab in MARGINS:
        eq[lab] = {r["model"]: r for r in rd(path)
                   if r["source"] == "final11" and r["analysis"] == "matched"
                   and r["quantity"] == "diff_vs_base"}
    base = eq["0.05"]
    order = sorted(base, key=lambda k: float(base[k]["pooled"]))

    sch = [(lab, diffs(p)) for p, lab in SCHEMES]
    power = rd("stats/power.tsv")
    main_d = diffs("main/sens_main_meta.tsv")
    leak_d = diffs("leakage/noslkb_study_meta_meta.tsv")

    fig = plt.figure(figsize=(S.WIDTH, 126 * S.MM))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[0.94, 0.92, 0.88],
                  height_ratios=[1.0, 0.50], wspace=0.86, hspace=0.42,
                  left=0.185, right=0.995, top=0.935, bottom=0.085)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[1, 2])

    # -- a: is the difference small enough to call it the same? ------------
    ax_a.axvspan(-MARGIN, MARGIN, color=S.FILL[0], lw=0, zorder=0)
    for e in (-MARGIN, MARGIN):
        ax_a.axvline(e, color=S.EDGE, lw=S.LW_AXIS, zorder=0)
    ax_a.axvline(0, color=S.INK, ls=(0, (2, 2)), lw=S.LW_AXIS, zorder=S.Z_REF)
    for i, k in enumerate(order):
        r = base[k]
        lo, hi = float(r["lower_one_sided_95"]), float(r["upper_one_sided_95"])
        inside = r["equivalent_within_margin"] == "yes"
        ax_a.plot([lo, hi], [i, i],
                  color=S.RAMP[round(i / (len(order) - 1)
                                     * (len(S.RAMP) - 1))],
                  lw=3.4, solid_capstyle="round", zorder=S.Z_SUM)
        ax_a.scatter([float(r["pooled"])], [i], s=13, c=S.INK, lw=0.5,
                     edgecolors="#FFFFFF", zorder=S.Z_HI)
        for x, lab in zip(COL, [m for _, m in MARGINS]):
            ok = eq[lab][k]["equivalent_within_margin"] == "yes"
            ax_a.scatter([x], [i], s=16,
                         facecolors=S.RAMP[5] if ok else "#FFFFFF",
                         edgecolors=S.RAMP[5] if ok else S.FILL[5],
                         lw=0.7, zorder=S.Z_HI)
    ax_a.set_yticks(range(len(order)))
    ax_a.set_yticklabels([S.label_of(k) for k in order], fontsize=S.TICK,
                         color=S.INK)
    ax_a.spines["left"].set_visible(False)
    x_a, pad = S.left_align_ylabels(ax_a)
    ax_a.set_ylim(-1.5, len(order) - 0.25)
    ax_a.set_xlim(-0.065, 0.368)
    ax_a.set_xticks([0.0, 0.1, 0.2])
    ax_a.set_xticklabels([fmt(v) for v in (0.0, 0.1, 0.2)])
    ax_a.spines["bottom"].set_bounds(-0.065, 0.255)
    ax_a.xaxis.set_label_coords(0.34, -0.085)
    ax_a.set_xlabel("90% interval on \u0394AUROC", labelpad=13.0)
    for x, lab in zip(COL, [m for _, m in MARGINS]):
        ax_a.text(x, len(order) - 0.45, "\u00b1" + lab, fontsize=S.NOTE,
                  color=S.MUT, ha="center", va="center")
    ax_a.text(COL[1], len(order) + 0.75, "equivalent within",
              fontsize=S.NOTE, color=S.MUT, ha="center", va="center")
    ax_a.text(MARGIN + 0.006, -1.0, "equivalence margin, \u00b10.05",
              fontsize=S.NOTE, color=S.MUT, ha="left", va="center")
    S.panel(ax_a, "a", "Thirteen of the seventeen are equivalent to the "
                       "degree baseline", x=x_a)

    # -- b: does the matching rule change it? ------------------------------
    xs = list(range(len(sch)))
    swing = 0.0
    for k in sorted(main_d):
        ys = [d[k] for _, d in sch]
        mid = sum(ys) / len(ys)
        swing = max(swing, max(ys) - min(ys))
        dev = [y - mid for y in ys]
        lead = k in S.CONTROL
        ax_b.plot(xs, dev, color=S.RAMP[5] if lead else S.FILL[5],
                  lw=1.0 if lead else 0.6, solid_capstyle="round",
                  zorder=S.Z_HI if lead else S.Z_CTX)
    ax_b.axhline(0, color=S.INK, ls=(0, (2, 2)), lw=S.LW_AXIS, zorder=S.Z_REF)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([lab for lab, _ in sch], fontsize=S.DENSE,
                         color=S.INK)
    ax_b.tick_params(axis="x", length=0, pad=3)
    ax_b.set_xlim(-0.3, len(sch) - 0.7)
    ax_b.set_ylim(-0.012, 0.012)
    ax_b.set_yticks([-0.01, 0.0, 0.01])
    ax_b.set_yticklabels([fmt(v) for v in (-0.01, 0.0, 0.01)])
    ax_b.set_xlabel("Degree bins used for matching")
    ax_b.set_ylabel("Change in \u0394AUROC", linespacing=1.35)
    ax_b.text(-0.26, 0.0112, "each line is one predictor",
              fontsize=S.NOTE, color=S.MUT, ha="left", va="top")
    ax_b.text(len(sch) - 0.74, -0.0112, "widest swing %.3f" % swing,
              fontsize=S.NOTE, color=S.MUT, ha="right", va="bottom")
    S.panel(ax_b, "b", "Nor the matching rule",
            x=S.tight_left_x(ax_b))

    # -- c: how large a difference would have been found? ------------------
    t = [float(r["target"]) - 0.5 for r in power]
    p = [float(r["diff_excl_0"]) for r in power]
    reps = int(float(power[0]["reps"]))
    ax_c.axhline(0.8, color=S.MUT2, ls=(0, (2, 2)),
                 lw=S.LW_AXIS, zorder=S.Z_REF)
    z = 1.959963985
    wl, wh = [], []
    for v in p:
        c = (v + z * z / (2 * reps)) / (1 + z * z / reps)
        h = (z / (1 + z * z / reps)
             * ((v * (1 - v) / reps + z * z / (4 * reps * reps)) ** 0.5))
        wl.append(max(c - h, 0.0))
        wh.append(min(c + h, 1.0))
    ax_c.fill_between(t, wl, wh, color=S.TINT_B, lw=0, zorder=S.Z_CTX)
    ax_c.plot(t, p, color=S.CALC, lw=S.LW_EMPH, solid_capstyle="round",
              zorder=S.Z_HI)
    ax_c.scatter(t, p, s=13, c=S.CALC, lw=0.5, edgecolors="#FFFFFF",
                 zorder=S.Z_HI)
    hit = next((a for a, b in zip(t, p) if b >= 0.8), None)
    if hit is not None:
        ax_c.plot([hit, hit], [0.0, 0.8], color=S.MUT2, ls=(0, (2, 2)),
                  lw=S.LW_AXIS, zorder=S.Z_REF)
    ax_c.set_xlim(-0.004, 0.106)
    ax_c.set_ylim(-0.04, 1.08)
    ax_c.set_xticks([0.0, 0.05, 0.10])
    ax_c.set_xticklabels([fmt(v) for v in (0.0, 0.05, 0.10)])
    ax_c.set_yticks([0.0, 0.5, 1.0])
    ax_c.set_yticklabels(["0", "0.5", "1"])
    ax_c.set_xlabel("True \u0394AUROC planted")
    ax_c.set_ylabel("Share of runs that\nfound it", linespacing=1.35)
    ax_c.text(0.0, 0.815, "4 runs in 5", fontsize=S.NOTE, color=S.MUT,
              ha="left", va="bottom")
    ax_c.text(0.0, 1.05, "%d runs at each point" % reps, fontsize=S.NOTE,
              color=S.MUT, ha="left", va="bottom")
    ax_c.text(0.104, 0.35, "band: 95%", fontsize=S.NOTE, color=S.MUT,
              ha="right", va="center")
    S.panel(ax_c, "c", "A gap of 0.05 would show",
            x=S.tight_left_x(ax_c))

    # -- d: does training on the same database explain it? -----------------
    keys = [k for k in sorted(leak_d) if k in main_d]
    lim = (-0.012, 0.055)
    ax_d.plot(lim, lim, color=S.MUT2, ls=(0, (2, 2)), lw=S.LW_AXIS,
              zorder=S.Z_REF)
    shift = sorted(abs(leak_d[k] - main_d[k]) for k in keys)
    for k in keys:
        x, y = main_d[k], leak_d[k]
        ax_d.plot([x, x], [x, y], color=S.FILL[4], lw=0.8,
                  solid_capstyle="round", zorder=S.Z_CTX)
        ax_d.scatter([x], [y], s=13,
                     c=S.ramp_of(abs(y - x), shift[0], shift[-1]),
                     marker=S.marker_of(k), lw=0.5, edgecolors="#FFFFFF",
                     zorder=S.Z_HI)
    ax_d.set_xlim(*lim)
    ax_d.set_ylim(*lim)
    ax_d.set_xticks([0.0, 0.02, 0.04])
    ax_d.set_yticks([0.0, 0.02, 0.04])
    ax_d.set_xticklabels(["0.00", "0.02", "0.04"])
    ax_d.set_yticklabels(["0.00", "0.02", "0.04"])
    ax_d.set_xlabel("\u0394AUROC, all pairs")
    ax_d.set_ylabel("\u0394AUROC, database\npairs dropped", linespacing=1.35)
    ax_d.text(0.97, 0.03, "stems: the shift\nnone past \u00b10.05",
              transform=ax_d.transAxes, fontsize=S.NOTE, color=S.MUT,
              ha="right", va="bottom", linespacing=1.45)
    S.panel(ax_d, "d", "Nor dropping shared pairs",
            x=S.tight_left_x(ax_d))

    S.align_left_edges(fig, ax_a, [ax_b, ax_c, ax_d])
    S.align_right_edges(fig, ax_a, [ax_d])
    S.align_xlabels_bottom(fig, [ax_b, ax_c, ax_d])
    S.save(fig, OUT, "Fig4_what_it_does_not_depend_on")
    plt.close(fig)
    eqn = sum(1 for k in order
              if base[k]["equivalent_within_margin"] == "yes")
    print("a=%d (%d equivalent)  b=%d schemes  c=%d targets  d=%d predictors"
          % (len(order), eqn, len(sch), len(power), len(keys)))


if __name__ == "__main__":
    main()
