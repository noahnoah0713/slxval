"""Shared figure style, measured from the NSC figure specification.

Sizes, strokes and colours are defined here only. Never write one at a call
site: that is how the drift recorded in the specification happened.
"""

import os
import io
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

MM = 1.0 / 25.4
WIDTH = 150 * MM            # the width the report places a body figure at

# -- type ------------------------------------------------------------------
PANEL_LETTER = 8.0
CLAIM = 7.0
LABEL = 7.0
TICK = 6.2
SERIES = 6.8
NOTE = 5.9
DENSE = 5.5

# -- colour ----------------------------------------------------------------
# Neutrals are greyscale levels, as the shipped figures write them.
INK = "0.102"
MUT = "0.29"
MUT2 = "0.349"
FILL = ["#EDEFF2", "#E3E8EE", "#DFE2E6", "#D5D9DE",
        "#C7CCD1", "#B4B9BF", "#8C9196"]
CTX = FILL[3]       # background marks
BAR = FILL[6]       # interval bars: dark enough to survive the print
EDGE = FILL[5]      # the edge of a shaded region

# The two hues, and the single rule that assigns them.
#   EXPT  a score read off the screens themselves
#   CALC  a score computed without a repeat of the experiment
CALC, EXPT = "#0072B2", "#D55E00"
TINT_B, TINT_O = "#CCE4F2", "#F7DCCC"
# One hue, light to dark: the sequential ramp a magnitude may be shaded by.
# A second saturated hue would claim a second meaning; a ramp of the first
# claims none, so bar length and bar depth say the same thing twice.
RAMP = ["#BFDCEF", "#9BC8E5", "#77B4DB", "#539FCE", "#2E8BC2",
        "#0C78B4", "#06639A"]


def ramp_of(v, lo, hi):
    if hi <= lo:
        return RAMP[-1]
    k = (v - lo) / (hi - lo)
    return RAMP[max(0, min(len(RAMP) - 1, int(k * len(RAMP))))]


def tint_of(name):
    """The pale companion of each hue, for the individual screens that sit
    behind a pooled estimate."""
    return TINT_O if name in FROM_EXPERIMENT else TINT_B

# -- strokes ---------------------------------------------------------------
LW_AXIS = 0.5
LW_REF = 0.6
LW_DATA = 1.0
LW_EMPH = 1.5

Z_REF, Z_CTX, Z_SUM, Z_HI = 1, 2, 3, 4

KNOCK = dict(facecolor="#FFFFFF", edgecolor="none", pad=0.8)

MINUS = "\u2212"

# Read off the screens: a replicate measurement, the call made from it, and
# the gene's degree within the screen.
FROM_EXPERIMENT = {"REPLICATE", "REPL_CALL", "SCREENDEG"}
# Computed here as controls rather than taken from a publication.
CONTROL = {"FEATMODEL_DN", "COEXP", "COEXP_ABS", "COESS", "COESS_ABS"}
# The degree baseline itself: the reference every other row is read against.
BASELINE = {"DEG"}
# Everything this study computed itself, whichever hue it carries.
COMPUTED_HERE = FROM_EXPERIMENT | CONTROL | BASELINE

PRETTY = {
    "DEG": "Degree baseline",
    "REPLICATE": "Replicate measurement",
    "REPL_CALL": "Replicate call",
    "SCREENDEG": "Degree within the screen",
    "FEATMODEL_DN": "Feature model",
    "COEXP_ABS": "Expression correlation |r|",
    "COEXP": "Expression correlation",
    "COESS_ABS": "Dependency correlation |r|",
    "COESS": "Dependency correlation",
    "NSF4SL_DN": "NSF4SL (deg. neg.)",
    "MGE4SL_DN": "MGE4SL (deg. neg.)",
}


def colour_of(name):
    """Ink is the degree baseline, vermillion is read off the screens, blue
    is computed without a repeat of the experiment. The same three mean the
    same three in every figure."""
    if name in BASELINE:
        return INK
    return EXPT if name in FROM_EXPERIMENT else CALC


def marker_of(name):
    """Hue says where the score came from, marker says who computed it. The
    two questions are independent, so they get independent channels and the
    figure still reads in greyscale."""
    return "D" if name in COMPUTED_HERE else "o"


def size_of(name, base=9.0):
    return base * 1.7 if name in FROM_EXPERIMENT | BASELINE else base


FACES = ["Helvetica Neue", "TeX Gyre Heros", "Nimbus Sans",
         "Helvetica", "Arial", "Liberation Sans"]


def resolved_face():
    """The first face in FACES this machine actually has, and its file.
    Reported on every run: the layout is tuned on whichever face draws it."""
    from matplotlib import font_manager as fmgr
    have = {f.name for f in fmgr.fontManager.ttflist}
    for name in FACES:
        if name in have:
            return name, fmgr.findfont(fmgr.FontProperties(family=name))
    return None, fmgr.findfont(fmgr.FontProperties(family="sans-serif"))


def label_of(name):
    return PRETTY.get(name, name)


def apply(announce=True):
    name, path = resolved_face()
    _FACE = name or "sans-serif"
    if announce:
        print("  face: %s  (%s)" % (_FACE, path))
    mpl.rcParams.update({
        "font.family": "sans-serif",
        # The face this machine has comes first, so the tuned layout ships.
        "font.sans-serif": FACES,
        "mathtext.fontset": "custom",
        "mathtext.rm": _FACE,
        "mathtext.it": _FACE + ":italic",
        "mathtext.bf": _FACE + ":bold",
        "mathtext.sf": _FACE,
        "mathtext.tt": _FACE,
        "mathtext.cal": _FACE + ":italic",
        "mathtext.default": "it",
        "font.size": LABEL,
        "axes.labelsize": LABEL,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "legend.fontsize": TICK,
        "axes.linewidth": LW_AXIS,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": LW_AXIS,
        "ytick.major.width": LW_AXIS,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=[CALC, EXPT, MUT, CTX]),
        "savefig.dpi": 600,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel(ax, letter, claim, x=-0.13, dy_pt=16.5, gap_pt=5.5,
          linespacing=1.35):
    """Set the letter beside the claim, both on one baseline, a fixed
    distance above the axes in points. Two things are measured rather than
    given: the baseline, because the letter is set larger and a box anchor
    would drop it by a difference of ascents that varies with the face; and
    the gap after the letter, because an offset in axes fractions is a
    different gap in every panel the figure holds."""
    fig = ax.figure
    pos = ax.get_position()
    w_pt = pos.width * fig.get_size_inches()[0] * 72.0
    h_pt = pos.height * fig.get_size_inches()[1] * 72.0
    y = 1.0 + dy_pt / h_pt
    t = ax.text(x, y, letter, transform=ax.transAxes,
                fontsize=PANEL_LETTER, fontweight="bold", va="baseline",
                ha="left", color=INK)
    fig.canvas.draw()
    lw_pt = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 72.0
    x_claim = x + (lw_pt + gap_pt) / w_pt
    step = CLAIM * linespacing / h_pt
    for k, line in enumerate(claim.split("\n")):
        ax.text(x_claim, y - k * step, line, transform=ax.transAxes,
                fontsize=CLAIM, va="baseline", ha="left", color=INK)


def left_align_ylabels(ax, pad_pt=None, gap_pt=5.7):
    """Set the category labels flush left, leaving gap_pt between the longest
    label and the axis, and return the x, in axes coordinates, of that left
    edge so the panel letter can sit on the same rule. The pad is measured
    from the rendered labels, so a change of font keeps the same gap."""
    ax.tick_params(axis="y", length=0)
    for t in ax.get_yticklabels():
        t.set_ha("left")
    if pad_pt is None:
        fig = ax.figure
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        widths = [t.get_window_extent(r).width
                  for t in ax.get_yticklabels() if t.get_text()]
        pad_pt = max(widths) / fig.dpi * 72.0 + gap_pt
    ax.tick_params(axis="y", pad=pad_pt)
    out_pad = pad_pt
    w_pt = (ax.get_position().width
            * ax.figure.get_size_inches()[0] * 72.0)
    return -out_pad / w_pt, out_pad


def drop_category_spine(ax, axis="y"):
    ax.tick_params(axis=axis, length=0)
    ax.spines["left" if axis == "y" else "bottom"].set_visible(False)


TARGET_PT = 150 / 25.4 * 72      # the placed width, in points


def align_xlabels_bottom(fig, axes):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [(ax, ax.xaxis.label.get_window_extent(r)) for ax in axes]
    floor = min(b.y0 for _, b in boxes)
    for ax, b in boxes:
        d = (b.y0 - floor) / fig.dpi * 72.0
        if d > 0.01:
            ax.xaxis.labelpad += d
    fig.canvas.draw()


COLLISION_EM = float(os.environ.get("SLXVAL_EM", "1.25"))


def text_collisions(fig, pad_pt=0.4, em=None):
    """Pairs of texts whose boxes overlap, and texts a drawn line or mark
    crosses. Texts are compared across every panel, not only within one:
    two panels that each read cleanly can still print on top of each other.
    Eyeballing a figure at a tenth of its size hides exactly this.

    em inflates every text box to that many em tall, centred on the box the
    current face reports. A face that reports a tight 1.00 em passes layouts
    that the same figure fails in Helvetica Neue, whose metrics run to about
    1.478 em; measuring against the tallest face the stack can resolve keeps
    a machine without that font from certifying a layout it cannot see."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pad = pad_pt * fig.dpi / 72.0
    boxes, bad = [], []
    e = COLLISION_EM if em is None else em

    def box(t):
        bb = t.get_window_extent(r)
        if not e:
            return bb
        h = t.get_fontsize() * e * fig.dpi / 72.0
        if h <= bb.height:
            return bb
        g = (h - bb.height) / 2.0
        return bb.expanded(1.0, h / bb.height) if bb.height else bb.padded(g)

    for ax in fig.axes:
        for t in ax.texts:
            if t.get_text().strip():
                boxes.append((t, box(t)))
        for t in (ax.xaxis.label, ax.yaxis.label):
            if t.get_text().strip():
                boxes.append((t, box(t)))
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            if t.get_text().strip() and t.get_visible():
                boxes.append((t, box(t)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if (a.x0 - pad < b.x1 and b.x0 - pad < a.x1
                    and a.y0 - pad < b.y1 and b.y0 - pad < a.y1):
                bad.append(("text/text", boxes[i][0].get_text(),
                            boxes[j][0].get_text()))
    for ax in fig.axes:
        items = [(t, bb) for t, bb in boxes if t.axes is ax]
        for t, bb in items:
            for co in ax.collections:
                off = co.get_offsets()
                if len(off) and any(
                        bb.x0 - pad < x < bb.x1 + pad
                        and bb.y0 - pad < y < bb.y1 + pad
                        for x, y in co.get_offset_transform().transform(off)):
                    bad.append(("text/mark", t.get_text(), ""))
                    break
            if t.get_bbox_patch() is not None:
                continue          # a knockout hides whatever runs behind it
            for ln in ax.lines:
                p = ln.get_transform().transform(ln.get_xydata())
                if len(p) < 2:
                    continue
                pts = [p[i] + (p[i + 1] - p[i]) * f
                       for i in range(len(p) - 1)
                       for f in np.linspace(0.0, 1.0, 40)]
                if any(bb.x0 < x < bb.x1 and bb.y0 < y < bb.y1
                       for x, y in pts):
                    bad.append(("text/line", t.get_text(), ln.get_label()))
                    break
    return bad


def spread(ys, min_sep):
    """Push labels apart to a minimum separation while keeping their order
    and their centre of mass, so a label still sits next to its own line."""
    out = list(ys)
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    for k in range(1, len(order)):
        i, j = order[k - 1], order[k]
        if out[j] - out[i] < min_sep:
            out[j] = out[i] + min_sep
    shift = sum(ys) / len(ys) - sum(out) / len(out)
    return [v + shift for v in out]


def tight_left_x(ax):
    """Where this panel's own content starts, in its axes fractions. Its
    tick labels and axis title hang outside the axes box by an amount that
    depends on their width, so the rule they stand on has to be measured."""
    fig = ax.figure
    fig.canvas.draw()
    p = ax.get_position()
    x0 = ax.get_tightbbox(fig.canvas.get_renderer()).x0 / (
        fig.get_size_inches()[0] * fig.dpi)
    return (x0 - p.x0) / p.width


def same_left_x(ref, ref_x, ax):
    """The axes fraction that puts ax's letter on the same vertical rule as
    ref's, which sits at ref_x in ref's own fractions."""
    a, b = ref.get_position(), ax.get_position()
    return (a.x0 + ref_x * a.width - b.x0) / b.width


def align_left_edges(fig, ref, axes):
    """Slide a row of panels left together until the first one's content
    starts on the same vertical rule as the reference panel's. A row whose
    labels are short otherwise sits indented behind a row whose labels are
    long, and the two rows read as misaligned."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    w_px = fig.get_size_inches()[0] * fig.dpi
    d = (axes[0].get_tightbbox(r).x0 - ref.get_tightbbox(r).x0) / w_px
    for ax in axes:
        p = ax.get_position()
        ax.set_position([p.x0 - d, p.y0, p.width, p.height])
    fig.canvas.draw()


def align_right_edges(fig, ref, others):
    """Narrow each panel until everything it draws ends on the same vertical
    rule as the reference panel. A panel whose ticks or axis title sit on its
    right carries them past the grid cell it was given, so the figure's right
    wall is set by that overhang rather than by the panels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    w_px = fig.get_size_inches()[0] * fig.dpi
    target = ref.get_tightbbox(r).x1
    for ax in others:
        d = (ax.get_tightbbox(r).x1 - target) / w_px
        p = ax.get_position()
        ax.set_position([p.x0, p.y0, p.width - d, p.height])
    fig.canvas.draw()


def ink_bbox(fig, dpi=300):
    """The bounds of what is actually drawn, in figure inches. A tight bbox
    uses each text's font box, which reaches above the cap height by however
    much the face declares; the overshoot differs between faces, so trimming
    to it leaves a band of white whose depth depends on the font. The tight
    bbox is measured first because it can reach outside the figure, and the
    canvas buffer alone would cut whatever lies there."""
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches=tb, pad_inches=0.0)
    buf.seek(0)
    img = plt.imread(buf)
    rgb = img[..., :3].min(axis=2)
    ink = rgb < (250 / 255.0)
    if img.shape[2] == 4:
        ink &= img[..., 3] > 0
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    h, w = ink.shape
    return Bbox.from_extents(
        tb.x0 + cols[0] / dpi,
        tb.y0 + (h - 1 - rows[-1]) / dpi,
        tb.x1 - (w - 1 - cols[-1]) / dpi,
        tb.y1 - rows[0] / dpi)


def save(fig, out, stem, target_pt=TARGET_PT):
    """Trim the canvas to the drawn content, then rescale so the trimmed
    width is exactly the width the page places it at. Cropping to the content
    and fixing the width are otherwise in conflict: tight bounds make the
    output size depend on what was drawn."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    target_in = target_pt / 72.0
    for kind, u, v in text_collisions(fig):
        print("  collision %s: %r / %r" % (kind, u, v))
    for _ in range(10):
        bb = ink_bbox(fig, dpi=600)
        if abs(bb.width - target_in) < 0.0002:
            break
        k = target_in / bb.width
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * k, h * k)
    kw = dict(bbox_inches=ink_bbox(fig, dpi=600), pad_inches=0.0)
    fig.savefig(out / (stem + ".pdf"), **kw)
    fig.savefig(out / (stem + ".png"), dpi=600, **kw)
