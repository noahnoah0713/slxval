"""Figure 1: the degree baseline, what clears it, and what matching removes."""

import collections
import csv
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.transforms import blended_transform_factory

import style as S

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("SLXVAL_RESULTS", HERE.parent / "results"))
OUT = Path(os.environ.get("SLXVAL_FIGOUT", HERE / "out"))
MARGIN = 0.05            # the equivalence margin the manuscript tests against
GAP = 1.2                # blank rows between the blocks of panel a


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
    ctl = sorted((r for r in diff if r["predictor"] in S.CONTROL),
                 key=lambda r: float(r["pooled"]))
    pub = sorted((r for r in diff
                  if r["predictor"] not in S.FROM_EXPERIMENT | S.CONTROL),
                 key=lambda r: float(r["pooled"]))
    rows, y = [], 0.0
    for bi, blk in enumerate([pub, ctl, expt]):
        if bi:
            y += GAP
        for r in blk:
            rows.append((y, r))
            y += 1.0
    top = rows[-1][0]
    n_blue = len(pub) + len(ctl)
    blue_at = {id(r): i for i, r in enumerate(pub + ctl)}

    scheme_study = collections.defaultdict(dict)
    for r in rd("ceiling/ceiling_study.tsv"):
        if r["predictor"] == "DEG":
            scheme_study[r["study"]][r["analysis"]] = float(r["auroc"])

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

    fig = plt.figure(figsize=(S.WIDTH, 160 * S.MM))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 0.92],
                  height_ratios=[1.0, 0.40], wspace=0.60, hspace=0.46,
                  left=0.195, right=0.995, top=0.935, bottom=0.075)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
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
        col = (S.EXPT if name in S.FROM_EXPERIMENT
               else S.RAMP[round(blue_at[id(r)] / (n_blue - 1)
                                 * (len(S.RAMP) - 1))])
        pts = per.get(name, [])
        if pts:
            ax_a.scatter(pts, y + rng.uniform(-0.17, 0.17, len(pts)),
                         s=5.0, c=S.FILL[4], marker="o", lw=0,
                         zorder=S.Z_CTX)
        ax_a.plot([lo, hi], [y, y], color=col, lw=2.8,
                  solid_capstyle="round", zorder=S.Z_SUM)
        ax_a.scatter([p], [y], s=S.size_of(name, base=13.0), c=col,
                     marker=S.marker_of(name), lw=0.5,
                     edgecolors="#FFFFFF", zorder=S.Z_HI)
    ax_a.set_yticks([y for y, _ in rows])
    ax_a.set_yticklabels([S.label_of(r["predictor"]) for _, r in rows],
                         fontsize=S.TICK, color=S.INK)
    ax_a.spines["left"].set_visible(False)
    x_left, _ = S.left_align_ylabels(ax_a)
    ax_a.set_ylim(-2.9, top + 1.3)
    ax_a.set_xlim(-0.095, 0.455)
    ticks = [0.0, 0.1, 0.2, 0.3, 0.4]
    ax_a.set_xticks(ticks)
    ax_a.set_xticklabels([fmt(v) for v in ticks])
    ax_a.set_xlabel("\u0394AUROC  (predictor " + S.MINUS + " degree baseline)")

    head = blended_transform_factory(ax_a.transAxes, ax_a.transData)
    ax_a.text(x_left, top + 0.95, "read off the screens", fontsize=S.NOTE,
              color=S.EXPT, ha="left", va="center", transform=head)
    ax_a.text(x_left, rows[len(pub)][0] + len(ctl) - 0.05, "computed here",
              fontsize=S.NOTE, color=S.RAMP[4], ha="left", va="center",
              transform=head)
    ax_a.text(x_left, len(pub) - 0.05, "published predictors",
              fontsize=S.NOTE, color=S.RAMP[6], ha="left", va="center",
              transform=head)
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
    ax_a.text(MARGIN + 0.008, -0.80, "degree baseline", fontsize=S.NOTE, color=S.MUT,
              ha="left", va="center")
    ax_a.text(MARGIN + 0.008, -2.15, "equivalence margin, \u00b10.05",
              fontsize=S.NOTE, color=S.MUT,
              ha="left", va="center")
    S.panel(ax_a, "a", "A repeat of the experiment clears the degree "
                       "baseline; no published predictor does",
            x=x_left)

    # -- b: the baseline in each screen ------------------------------------
    ax_b.axvline(0.5, color=S.INK, ls=(0, (2, 2)), lw=S.LW_AXIS, zorder=S.Z_REF)
    for i, r in enumerate(deg_study):
        a, lo, hi = float(r["auroc"]), float(r["lo"]), float(r["hi"])
        ax_b.plot([lo, hi], [i, i], color=S.FILL[3], lw=2.6,
                  solid_capstyle="round", zorder=S.Z_CTX)
        ax_b.scatter([a], [i], s=13, c=S.INK, lw=0.5,
                     edgecolors="#FFFFFF", zorder=S.Z_HI)
        ax_b.text(0.885, i, "{:,}".format(int(r["n_pos"])), fontsize=S.DENSE,
                  color=S.MUT, ha="right", va="center")
    labs = [r["study"] for r in deg_study]
    labs[-1] = "PMID " + labs[-1]
    ax_b.set_yticks(range(len(deg_study)))
    ax_b.set_yticklabels(labs, fontsize=S.DENSE, color=S.INK)
    S.drop_category_spine(ax_b)
    ax_b.set_ylim(-2.05, len(deg_study) + 0.95)
    ax_b.set_xlim(0.10, 0.90)
    ax_b.text(0.885, len(deg_study) + 0.35, "positives", fontsize=S.NOTE,
              color=S.MUT, ha="right", va="center")
    ax_b.set_xticks([0.25, 0.5, 0.75])
    ax_b.set_xlabel("AUROC of the degree baseline")
    ax_b.text(0.515, len(deg_study) + 0.35, "chance", fontsize=S.NOTE,
              color=S.MUT, ha="left", va="center")
    ax_b.text(0.115, -1.35, "n = 8,246 matched positives",
              fontsize=S.NOTE, color=S.MUT, ha="left", va="center",
              bbox=S.KNOCK)
    S.panel(ax_b, "b", "The baseline sits at chance in every screen",
            x=S.tight_left_x(ax_b))

    # -- c: what matching removes -----------------------------------------
    xs = list(range(len(deg_scheme)))
    ys = [p for _, p, _, _ in deg_scheme]
    los = [lo for _, _, lo, _ in deg_scheme]
    his = [hi for _, _, _, hi in deg_scheme]
    ax_c.plot([0, len(deg_scheme) - 1], [0.5, 0.5], color=S.INK,
              ls=(0, (2, 2)), lw=S.LW_AXIS, zorder=S.Z_REF)
    keys = [k for k, _ in schemes]
    for d in scheme_study.values():
        ax_c.plot(xs, [d[k] for k in keys], color=S.FILL[4], lw=0.7,
                  solid_capstyle="round", zorder=S.Z_CTX)
    ax_c.plot(xs, ys, color=S.INK, lw=S.LW_EMPH, solid_capstyle="round",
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
    ax_c.set_ylim(0.355, 0.675)
    ax_c.set_yticks([0.40, 0.50, 0.60])
    ax_c.set_ylabel("AUROC of the\ndegree baseline", linespacing=1.35)
    ax_c.set_xlabel("Matched on")
    ax_c.text(-0.40, 0.487, "chance", fontsize=S.NOTE, color=S.MUT,
              ha="left", va="top")
    ax_c.text(-0.33, 0.651, "thin lines: the 5 screens", fontsize=S.NOTE,
              color=S.MUT, ha="left", va="center")
    ax_c.text(len(xs) - 0.62, 0.3672, "used throughout", fontsize=S.NOTE,
              color=S.INK, ha="right", va="center")
    S.panel(ax_c, "c", "Matching pulls every screen to chance",
            x=S.tight_left_x(ax_c))

    S.align_left_edges(fig, ax_a, [ax_b, ax_c])
    S.align_right_edges(fig, ax_a, [ax_c])
    S.align_xlabels_bottom(fig, [ax_b, ax_c])
    S.save(fig, OUT, "Fig1_degree_baseline_and_ceiling")
    plt.close(fig)
    print("rows a=%d (%d+%d)  b=%d  c=%d"
          % (len(rows), len(pub) + len(ctl), len(expt), len(deg_study),
         len(deg_scheme)))


if __name__ == "__main__":
    main()
