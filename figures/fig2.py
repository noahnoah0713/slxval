"""Figure 2: where the apparent accuracy comes from, and where it goes."""

import collections
import csv
import os
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.transforms import blended_transform_factory

import style as S

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("SLXVAL_RESULTS", HERE.parent / "results"))
OUT = Path(os.environ.get("SLXVAL_FIGOUT", HERE / "out"))

GAP = 1.2                # blank rows between the blocks of panel a
BARW = 4.0               # bar thickness, points
DOTY = 0.27              # context dots, rows above each bar
X_GAP = 0.745            # where panel b's gap column is right-aligned

PROP = {"ppi_edge": "Protein interaction",
        "coexp_top10": "Co-expression, top decile",
        "kg_edge": "Knowledge-graph edge",
        "deg_top10": "Degree, top decile",
        "same_group": "Same functional group"}

FAMILY = {"GENE_ADD": "Gene identity",
          "GENE_FEAT": "Gene features",
          "PAIR_FEAT_NET": "Pair + network",
          "PAIR_FEAT": "Pair features"}

SPLIT = [("random", "random\npairs"), ("cv2", "one gene\nunseen"),
         ("cv3", "both genes\nunseen")]


def rd(p):
    with open(RES / p) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main():
    S.apply()

    topk = rd("depth/error_topk.tsv")
    conc = [r for r in topk if r["category"] == "deg_top10"]
    other = collections.defaultdict(list)
    for r in topk:
        if r["category"] != "deg_top10":
            other[r["predictor"]].append(float(r["share_in_top"]))
    conc.sort(key=lambda r: float(r["share_in_top"]))
    base = float(conc[0]["base_rate"])

    enr = rd("depth/error_enrichment.tsv")
    enr.sort(key=lambda r: float(r["ratio"]))

    dom = collections.defaultdict(list)
    for r in rd("depth/in_domain.tsv"):
        dom[(r["split"], r["model"])].append(float(r["auroc"]))

    fig = plt.figure(figsize=(S.WIDTH, 132 * S.MM))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[0.84, 1.0],
                  height_ratios=[1.0, 0.38], wspace=0.54, hspace=0.42,
                  left=0.195, right=0.995, top=0.935, bottom=0.075)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # -- a: what the top of each ranking is made of ------------------------
    baseline = [r for r in conc if r["predictor"] in S.BASELINE]
    control = [r for r in conc if r["predictor"] in S.CONTROL]
    published = [r for r in conc
                 if r["predictor"] not in S.BASELINE | S.CONTROL]
    rows, y = [], 0.0
    for bi, blk in enumerate([control, published, baseline]):
        if bi:
            y += GAP
        for r in blk:
            rows.append((y, r))
            y += 1.0
    top = rows[-1][0]

    ax_a.set_axisbelow(True)
    ax_a.set_xlim(0.0, 0.95)
    ax_a.set_ylim(-1.25, top + 0.75)
    ax_a.xaxis.grid(True, color=S.FILL[1], lw=S.LW_AXIS, zorder=0)
    ax_a.axvline(base, color=S.MUT2, ls=(0, (2, 2)), lw=S.LW_REF,
                 zorder=S.Z_REF)
    vals = [float(r["share_in_top"]) for _, r in rows]
    per_unit = (ax_a.get_position().width * fig.get_size_inches()[0] * 72.0
                / (0.95 - 0.0))
    cap = (BARW / 2.0) / per_unit
    for yy, r in rows:
        name = r["predictor"]
        v = float(r["share_in_top"])
        col = (S.INK if name in S.BASELINE
               else S.ramp_of(v, min(vals), max(vals)))
        ax_a.scatter(other[name], [yy + DOTY] * len(other[name]), s=3.6,
                     c=S.FILL[4], lw=0, zorder=S.Z_CTX)
        ax_a.plot([cap, max(v - cap, cap)], [yy, yy], color=col, lw=BARW,
                  solid_capstyle="round", zorder=S.Z_SUM)
    ax_a.set_yticks([yy for yy, _ in rows])
    ax_a.set_yticklabels([S.label_of(r["predictor"]) for _, r in rows],
                         fontsize=S.TICK, color=S.INK)
    ax_a.spines["left"].set_visible(False)
    x_left, pad = S.left_align_ylabels(ax_a)
    ax_a.set_xticks([0.0, 0.25, 0.50, 0.75])
    ax_a.set_xlabel("Share of the top 100 pairs that touch a top-decile gene")

    ax_a.text(0.945, top + 0.95, "ranks by degree, by construction",
              fontsize=S.NOTE, color=S.INK, ha="right", va="center")
    head = blended_transform_factory(ax_a.transAxes, ax_a.transData)
    ax_a.text(x_left, rows[len(control)][0] + len(published) - 0.05,
              "published predictors", fontsize=S.NOTE, color=S.RAMP[6],
              ha="left", va="center", transform=head)
    ax_a.text(x_left, len(control) - 0.05, "computed here",
              fontsize=S.NOTE, color=S.RAMP[4], ha="left", va="center",
              transform=head)
    ax_a.text(base + 0.014, -0.70, "share among all pairs, %.3f" % base,
              fontsize=S.NOTE, color=S.MUT, ha="left", va="center")
    ax_a.text(0.945, -0.70, "grey dots: co-expression, knowledge graph, "
              "interaction, same group",
              fontsize=S.NOTE, color=S.MUT, ha="right", va="center")
    S.panel(ax_a, "a", "Most predictors spend their top picks on the "
                       "best-studied genes",
            x=x_left)

    # -- b: what actually separates the screens' positives -----------------
    for i, r in enumerate(enr):
        p, n = float(r["pos_share"]), float(r["neg_share"])
        ax_b.plot([n, p], [i, i], color=S.FILL[4], lw=1.8,
                  solid_capstyle="butt", zorder=S.Z_CTX)
        ax_b.scatter([n], [i], s=14, facecolors="#FFFFFF",
                     edgecolors=S.MUT, lw=0.7, zorder=S.Z_SUM)
        ax_b.scatter([p], [i], s=14, c=S.INK, lw=0, zorder=S.Z_HI)
        ax_b.text(X_GAP, i, "%+.1f" % (100 * (p - n)), fontsize=S.NOTE,
                  color=S.INK if p - n > 0.02 else S.MUT,
                  ha="right", va="center")
    ax_b.set_yticks(range(len(enr)))
    ax_b.set_yticklabels([PROP[r["category"]] for r in enr],
                         fontsize=S.DENSE, color=S.INK)
    ax_b.spines["left"].set_visible(False)
    x_left_b, _ = S.left_align_ylabels(ax_b, pad_pt=pad)
    ax_b.set_ylim(-1.15, len(enr) - 0.3)
    ax_b.set_xlim(0.0, X_GAP)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax_b.spines["bottom"].set_bounds(0.0, 0.6)
    ax_b.set_xlabel("Share of pairs", x=0.40)
    top_b = len(enr) - 1
    ax_b.text(X_GAP, top_b + 0.62, "gap, points", fontsize=S.NOTE,
              color=S.MUT, ha="right", va="center")
    ax_b.text(float(enr[top_b]["pos_share"]), top_b + 0.62, "positives",
              fontsize=S.NOTE, color=S.INK, ha="center", va="center")
    ax_b.text(float(enr[top_b]["neg_share"]), top_b + 0.62, "negatives",
              fontsize=S.NOTE, color=S.MUT, ha="center", va="center")
    ax_b.text(0.0, -0.80, "23 strata of the 8 screens", fontsize=S.NOTE,
              color=S.MUT, ha="left", va="center")
    S.panel(ax_b, "b", "Degree is not what separates a true pair",
            x=x_left_b)

    # -- c: what survives when the genes are new ---------------------------
    order = ["GENE_ADD", "GENE_FEAT", "PAIR_FEAT_NET", "PAIR_FEAT"]
    tones = [S.CALC, S.MUT, S.MUT2, S.FILL[6]]
    xs = list(range(len(SPLIT)))
    side = blended_transform_factory(ax_c.transAxes, ax_c.transData)
    ax_c.set_axisbelow(True)
    q = [st.quantiles(sorted(dom[(k, "GENE_ADD")]), n=4) for k, _ in SPLIT]
    ax_c.fill_between(xs, [a[0] for a in q], [a[2] for a in q],
                      color=S.TINT_B, lw=0, zorder=S.Z_CTX)
    ends = []
    for name, col in zip(order, tones):
        ys = [st.median(dom[(k, name)]) for k, _ in SPLIT]
        lead = name == "GENE_ADD"
        ax_c.plot(xs, ys, color=col,
                  lw=S.LW_EMPH if lead else 0.8, solid_capstyle="round",
                  zorder=S.Z_HI if lead else S.Z_SUM)
        ax_c.scatter(xs, ys, s=12 if lead else 7, c=col, lw=0,
                     zorder=S.Z_HI if lead else S.Z_SUM)
        ends.append((name, col, ys[-1]))
    for gy in (0.6, 0.7, 0.8):
        ax_c.plot([0, len(SPLIT) - 1], [gy, gy], color=S.FILL[1],
                  lw=S.LW_AXIS, zorder=0)
    ax_c.plot([0, len(SPLIT) - 1], [0.5, 0.5], color=S.INK, ls=(0, (2, 2)),
              lw=S.LW_AXIS, zorder=S.Z_REF)
    land = st.median(dom[(SPLIT[-1][0], "GENE_ADD")])
    ax_c.scatter([xs[-1]], [land], s=22, c=S.CALC, lw=0.9,
                 edgecolors="#FFFFFF", zorder=S.Z_HI + 1)
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels([lab for _, lab in SPLIT], fontsize=S.DENSE,
                         color=S.INK, linespacing=1.3)
    ax_c.tick_params(axis="x", length=0, pad=3)
    ax_c.set_xlim(-0.10, len(SPLIT) - 0.10)
    ax_c.set_ylim(0.446, 0.885)
    ax_c.spines["bottom"].set_bounds(ax_c.get_xlim()[0], len(SPLIT) - 1)
    ax_c.set_yticks([0.5, 0.6, 0.7, 0.8])
    ax_c.set_ylabel("AUROC inside the\ntraining database", linespacing=1.35)
    ax_c.set_xlabel("Held out")
    ax_c.text(0.02, 0.4725, "chance", fontsize=S.NOTE, color=S.MUT,
              ha="left", va="center", transform=side)
    span = ax_c.get_ylim()[1] - ax_c.get_ylim()[0]
    h_pt = (ax_c.get_position().height * fig.get_size_inches()[1] * 72.0)
    sep = (S.NOTE * 1.30) / h_pt * span
    lab_y = S.spread([e[2] for e in ends], sep)
    for (name, col, y0), y1 in zip(ends, lab_y):
        if abs(y1 - y0) > sep * 0.12:
            ax_c.plot([len(SPLIT) - 1 + 0.03, len(SPLIT) - 1 + 0.10],
                      [y0, y1], color=col, lw=S.LW_AXIS, zorder=S.Z_REF)
        ax_c.text(len(SPLIT) - 1 + 0.13, y1, FAMILY[name], fontsize=S.NOTE,
                  color=col, ha="left", va="center")
    ax_c.text(len(SPLIT) - 1 + 0.13, 0.868, "lines: median\nover 15 strata\nband: middle half",
              fontsize=S.NOTE, color=S.MUT, ha="left",
              va="top", linespacing=1.45)
    S.panel(ax_c, "c", "Gene identity carries it, and only until the genes "
                       "are new",
            x=S.tight_left_x(ax_c))

    S.align_right_edges(fig, ax_a, [ax_c])
    S.align_xlabels_bottom(fig, [ax_b, ax_c])
    S.save(fig, OUT, "Fig2_where_the_signal_lives")
    plt.close(fig)
    print("a=%d  b=%d  c=%d families" % (len(conc), len(enr), len(order)))


if __name__ == "__main__":
    main()
