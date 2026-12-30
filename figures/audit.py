"""List every colour a figure PDF actually paints, and flag palette leaks."""

import re
import sys
import zlib
from pathlib import Path

import style as S


def palette():
    def hx(h):
        h = h.lstrip("#")
        return tuple(round(int(h[i:i + 2], 16) / 255, 3) for i in (0, 2, 4))

    def gr(g):
        v = round(float(g), 3)
        return (v, v, v)

    allow = {hx(c) for c in [S.CALC, S.EXPT, S.TINT_B, S.TINT_O, *S.FILL, *S.RAMP]}
    allow |= {gr(g) for g in [S.INK, S.MUT, S.MUT2]}
    allow |= {(1.0, 1.0, 1.0), (0.0, 0.0, 0.0)}
    return allow


def streams(path):
    raw = Path(path).read_bytes()
    out = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw, re.S):
        try:
            out.append(zlib.decompress(m.group(1)).decode("latin-1"))
        except Exception:
            pass
    return out


def colours(path):
    found = {}
    for s in streams(path):
        for m in re.finditer(
                r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(rg|RG)", s):
            t = tuple(round(float(m.group(i)), 3) for i in (1, 2, 3))
            found[t] = found.get(t, 0) + 1
        for m in re.finditer(r"(?<![\d.])([\d.]+)\s+(g|G)(?![A-Za-z])", s):
            v = round(float(m.group(1)), 3)
            found[(v, v, v)] = found.get((v, v, v), 0) + 1
    return found


def leaks(path):
    allow = palette()
    return sorted(k for k in colours(path) if k not in allow)


def main(paths):
    bad_any = False
    for p in paths:
        found = colours(p)
        allow = palette()
        leaks_ = {k: v for k, v in found.items() if k not in allow}
        print("%s  %d distinct colours" % (Path(p).name, len(found)))
        for k, n in sorted(found.items(), key=lambda kv: -kv[1]):
            tag = "  LEAK" if k in leaks_ else ""
            print("    %-22s x%-5d%s" % (str(k), n, tag))
        if leaks_:
            bad_any = True
    return 1 if bad_any else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
