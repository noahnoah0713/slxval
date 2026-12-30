"""Shared figure style, measured from the NSC figure specification.

Sizes, strokes and colours are defined here only. Never write one at a call
site: that is how the drift recorded in the specification happened.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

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

MINUS = "\u2212"

# Read off the screens: a replicate measurement, the call made from it, and
# the gene's degree within the screen.
FROM_EXPERIMENT = {"REPLICATE", "REPL_CALL", "SCREENDEG"}
# Computed here as controls rather than taken from a publication.
CONTROL = {"FEATMODEL_DN", "COEXP", "COEXP_ABS", "COESS", "COESS_ABS"}
# Everything this study computed itself, whichever hue it carries.
COMPUTED_HERE = FROM_EXPERIMENT | CONTROL

PRETTY = {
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
    return EXPT if name in FROM_EXPERIMENT else CALC


def marker_of(name):
    """Hue says where the score came from, marker says who computed it. The
    two questions are independent, so they get independent channels and the
    figure still reads in greyscale."""
    return "D" if name in COMPUTED_HERE else "o"


def size_of(name, base=9.0):
    return base * 1.7 if name in FROM_EXPERIMENT else base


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


def panel(ax, letter, claim, x_letter=-0.13, x_claim=-0.04, dy_pt=22.0):
    """Anchor the letter and the claim by their top edge, a fixed distance
    above the axes in points. Panels of different heights then carry their
    first line on one rule, whether the claim runs to one line or two."""
    fig = ax.figure
    h_pt = ax.get_position().height * fig.get_size_inches()[1] * 72.0
    y = 1.0 + dy_pt / h_pt
    ax.text(x_letter, y, letter, transform=ax.transAxes,
            fontsize=PANEL_LETTER, fontweight="bold", va="top",
            ha="left", color=INK)
    ax.text(x_claim, y, claim, transform=ax.transAxes, fontsize=CLAIM,
            va="top", ha="left", color=INK, linespacing=1.35)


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
    w_pt = (ax.get_position().width
            * ax.figure.get_size_inches()[0] * 72.0)
    return -pad_pt / w_pt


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


def save(fig, out, stem, target_pt=TARGET_PT):
    """Trim the canvas to the drawn content, then rescale so the trimmed
    width is exactly the width the page places it at. Cropping to the content
    and fixing the width are otherwise in conflict: tight bounds make the
    output size depend on what was drawn."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    target_in = target_pt / 72.0
    for _ in range(6):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        if abs(bb.width - target_in) < 0.0004:
            break
        k = target_in / bb.width
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * k, h * k)
    kw = dict(bbox_inches="tight", pad_inches=0.0)
    fig.savefig(out / (stem + ".pdf"), **kw)
    fig.savefig(out / (stem + ".png"), dpi=600, **kw)
