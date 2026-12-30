"""Report what the rendered figure actually is: face, size, fonts, margins."""

import os
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg

import style as S
import audit

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("SLXVAL_FIGOUT", HERE / "out"))
TARGET_MM = 150.0


def report(stem):
    pdf = OUT / (stem + ".pdf")
    png = OUT / (stem + ".png")
    if not pdf.exists():
        print("  missing: %s" % pdf)
        return 1

    raw = pdf.read_bytes()
    box = re.search(rb"/MediaBox\s*\[([^\]]*)\]", raw)
    w_pt = h_pt = float("nan")
    if box:
        v = [float(x) for x in box.group(1).split()]
        w_pt, h_pt = v[2] - v[0], v[3] - v[1]
    target_pt = TARGET_MM / 25.4 * 72.0
    print("  size      %.3f x %.3f pt   (target %.3f, off by %+.3f)"
          % (w_pt, h_pt, target_pt, w_pt - target_pt))

    faces = sorted({m.decode() for m in
                    re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-_.]+)", raw)})
    for f in faces:
        print("  font      %s" % f.split("+")[-1])

    a = mpimg.imread(png)
    g = a[..., :3].mean(axis=2) if a.ndim == 3 else a
    ink = g < (250 / 255.0 if g.max() <= 1.0 else 250)
    h, w = ink.shape
    mm = w / TARGET_MM
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    print("  margin mm left %.2f  right %.2f  top %.2f  bottom %.2f"
          % (cols[0] / mm, (w - 1 - cols[-1]) / mm,
             rows[0] / mm, (h - 1 - rows[-1]) / mm))

    leaks = audit.leaks(pdf)
    print("  leaks     %d" % len(leaks))
    for c in leaks:
        print("            %s" % (c,))
    return 1 if leaks else 0


if __name__ == "__main__":
    name, path = S.resolved_face()
    print("  face      %s" % name)
    print("            %s" % path)
    stems = sys.argv[1:] or ["Fig1_degree_baseline_and_ceiling"]
    bad = 0
    for s in stems:
        print("\n%s" % s)
        bad += report(s)
    sys.exit(1 if bad else 0)
