"""Figure 1: the degree baseline, what clears it, and what matching removes."""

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
MARGIN = 0.05            # the equivalence margin the manuscript tests against
GAP = 2.1                # blank rows between the two groups of panel a


def rd(p):
    with open(RES / p) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def fmt(x):
    return ("%.2f" % x).replace("-", S.MINUS)


def main():
    S.apply()

    ceil = rd("ceiling/ceiling_meta.tsv")
    per = {}
    for r in rd("ceiling/ceiling_study.tsv"):
        if r["analysis"] == "syn_matched" and r["diff"]:
            per.setdefault(r["predictor"], []).append(float(r["diff"]))
    diff = [r for r in ceil if r["analysis"] == "syn_matched"
            and r["quantity"] == "diff_vs_base" and r["k_studies"] == "5"]
    expt = sorted((r for r in diff if r["predictor"] in S.FROM_EXPERIMENT),
                  key=lambda r: float(r["pooled"]))
    rest = sorted((r for r in diff if r["predictor"] not in S.FROM_EXPERIMENT),
                  key=lambda r: float(r["pooled"]))
    rows = [(i, r) for i, r in enumerate(rest)]
    rows += [(len(rest) + GAP + i, r) for i, r in enumerate(expt)]
    top = len(rest) + GAP + len(expt) - 1

    deg_study = [r for r in rd("main/sens_main_study.tsv")
                 if r["analysis"] == "matched" and r["model"] == "DEG"]
    deg_study.sort(key=lambda r: int(r["n_pos"]))

    schemes = [("unmatched", "none"), ("screen_matched", "screen degree"),
               ("gene_matched", "each gene"), ("syn_matched", "summed degree")]
    deg_scheme = []
    for key, name in schemes:
        for r in ceil:
            if (r["analysis"] == key and r["quantity"] == "auroc"
                    and r["predictor"] == "DEG" and r["k_studies"] == "5"):
                deg_scheme.append((name, float(r["pooled"]),
                                   float(r["lo"]), float(r["hi"])))

    fig = plt.figure(figsize=(S.WIDTH, 110 * S.MM))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[0.94, 1.0],
                  height_ratios=[0.86, 1.0], wspace=0.52, hspace=0.72,
                  left=0.175, right=0.995, top=0.895, bottom=0.085)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # -- a: pooled difference from the degree baseline --------------------
    ax_a.axvspan(-MARGIN, MARGIN, color=S.FILL[0], lw=0, zorder=0)
    for e in (-MARGIN, MARGIN):
        ax_a.axvline(e, color=S.EDGE, lw=S.LW_AXIS, zorder=0)
    ax_a.axvline(0, color=S.INK, ls=(0, (2, 2)), lw=S.LW_AXIS, zorder=S.Z_REF)
    rng = np.random.default_rng(7)
    for y, r in rows:
        name = r["predictor"]
        p, lo, hi = float(r["pooled"]), float(r["lo"]), float(r["hi"])
        col = S.colour_of(name)
        pts = per.get(name, [])
        if pts:
            ax_a.scatter(pts, y + rng.uniform(-0.17, 0.17, len(pts)),
                         s=5.0, c=S.FILL[4], marker="o", lw=0,
                         zorder=S.Z_CTX)
        ax_a.plot([lo, hi], [y, y], color=col, lw=S.LW_REF,
                  solid_capstyle="butt", zorder=S.Z_SUM)
        ax_a.scatter([p], [y], s=S.size_of(name), c=col,
                     marker=S.marker_of(name), lw=0.45,
                     edgecolors="#FFFFFF", zorder=S.Z_HI)
    ax_a.set_yticks([y for y, _ in rows])
    ax_a.set_yticklabels([S.label_of(r["predictor"]) for _, r in rows],
                         fontsize=S.TICK, color=S.INK)
    ax_a.spines["left"].set_visible(False)
    x_left, _ = S.left_align_ylabels(ax_a)
    ax_a.set_ylim(-1.7, top + 0.9)
    ax_a.set_xlim(-0.095, 0.455)
    ticks = [0.0, 0.1, 0.2, 0.3, 0.4]
    ax_a.set_xticks(ticks)
    ax_a.set_xticklabels([fmt(v) for v in ticks])
    ax_a.set_xlabel("\u0394AUROC  (predictor " + S.MINUS + " degree baseline)")

    ax_a.text(0.450, top + 0.55, "read off the screens", fontsize=S.NOTE,
              color=S.EXPT, ha="right", va="center")
    ax_a.text(0.450, len(rest) - 1 + GAP / 2.0,
              "computed without a repeat\nof the experiment",
              fontsize=S.NOTE, color=S.CALC, ha="right", va="center",
              linespacing=1.45)
    ky = 11.6
    for dy, mk, txt in ((0.0, "D", "computed here"),
                        (-1.1, "o", "published predictor")):
        ax_a.scatter([0.232], [ky + dy], s=9, c=S.MUT, marker=mk, lw=0,
                     zorder=S.Z_SUM)
        ax_a.text(0.250, ky + dy, txt, fontsize=S.NOTE, color=S.MUT,
                  ha="left", va="center")
    ax_a.text(0.232, ky - 2.3, "grey dots: the 5 screens\nbars: 95% CI",
              fontsize=S.NOTE, color=S.MUT,
              ha="left", va="top", linespacing=1.5)
    ax_a.text(MARGIN + 0.008, -0.70, "degree baseline", fontsize=S.NOTE, color=S.MUT,
              ha="left", va="center")
    ax_a.text(MARGIN + 0.008, -1.35, "equivalence margin, \u00b10.05",
              fontsize=S.NOTE, color=S.MUT,
              ha="left", va="center")
    S.panel(ax_a, "a", "A repeat of the experiment clears the degree "
                       "baseline;\nthe predictors stay inside the margin",
            x=x_left)

    # -- b: the baseline in each screen ------------------------------------
    ax_b.axvline(0.5, color=S.INK, ls=(0, (2, 2)), lw=S.LW_AXIS, zorder=S.Z_REF)
    for i, r in enumerate(deg_study):
        a, lo, hi = float(r["auroc"]), float(r["lo"]), float(r["hi"])
        ax_b.plot([lo, hi], [i, i], color=S.BAR, lw=S.LW_REF,
                  solid_capstyle="butt", zorder=S.Z_CTX)
        ax_b.scatter([a], [i], s=9, c=S.INK, lw=0, zorder=S.Z_HI)
    labs = [r["study"] for r in deg_study]
    labs[-1] = "PMID " + labs[-1]
    ax_b.set_yticks(range(len(deg_study)))
    ax_b.set_yticklabels(labs, fontsize=S.DENSE, color=S.INK)
    S.drop_category_spine(ax_b)
    ax_b.set_ylim(-1.75, len(deg_study) - 0.35)
    ax_b.set_xlim(0.10, 0.90)
    ax_b.set_xticks([0.25, 0.5, 0.75])
    ax_b.set_xlabel("AUROC of the degree baseline")
    ax_b.text(0.515, len(deg_study) - 0.6, "chance", fontsize=S.NOTE,
              color=S.MUT, ha="left", va="center")
    ax_b.text(0.115, -1.1, "n = 8,246 matched positives",
              fontsize=S.NOTE, color=S.MUT, ha="left", va="center",
              bbox=S.KNOCK)
    S.panel(ax_b, "b", "The baseline sits at chance in every screen",
            x=-0.285)

    # -- c: what matching removes -----------------------------------------
    xs = list(range(len(deg_scheme)))
    ys = [p for _, p, _, _ in deg_scheme]
    los = [lo for _, _, lo, _ in deg_scheme]
    his = [hi for _, _, _, hi in deg_scheme]
    ax_c.axhline(0.5, color=S.INK, ls=(0, (2, 2)), lw=S.LW_AXIS,
                 zorder=S.Z_REF)
    ax_c.fill_between(xs, los, his, color=S.FILL[1], lw=0, zorder=S.Z_CTX)
    ax_c.plot(xs, ys, color=S.INK, lw=S.LW_DATA, solid_capstyle="round",
              zorder=S.Z_SUM)
    for i, v in enumerate(ys):
        last = i == len(xs) - 1
        ax_c.scatter([i], [v], s=16 if last else 9, c=S.INK, lw=0,
                     zorder=S.Z_HI)
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels([n.replace(" ", "\n") for n, *_ in deg_scheme],
                         fontsize=S.DENSE, color=S.INK, linespacing=1.3)
    ax_c.tick_params(axis="x", length=0, pad=3)
    ax_c.set_xlim(-0.45, len(xs) - 0.55)
    ax_c.set_ylim(0.435, 0.655)
    ax_c.set_yticks([0.50, 0.55, 0.60, 0.65])
    ax_c.set_ylabel("AUROC of the\ndegree baseline", linespacing=1.35)
    ax_c.set_xlabel("Matched on")
    ax_c.text(-0.33, 0.506, "chance", fontsize=S.NOTE, color=S.MUT,
              ha="left", va="bottom")
    ax_c.text(len(xs) - 0.62, 0.4468, "used throughout", fontsize=S.NOTE,
              color=S.INK, ha="right", va="center")
    ax_c.text(0.08, 0.592, "band: 95% CI", fontsize=S.NOTE, color=S.MUT,
              ha="left", va="center")
    S.panel(ax_c, "c", "The stricter the matching, the less degree predicts",
            x=-0.285)

    for kind, u, v in S.text_collisions(fig):
        print("  collision %s: %r / %r" % (kind, u, v))
    S.align_xlabels_bottom(fig, [ax_a, ax_c])
    S.save(fig, OUT, "Fig1_degree_baseline_and_ceiling")
    plt.close(fig)
    print("rows a=%d (%d+%d)  b=%d  c=%d"
          % (len(rows), len(rest), len(expt), len(deg_study), len(deg_scheme)))


if __name__ == "__main__":
    main()
