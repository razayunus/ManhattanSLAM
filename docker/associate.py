#!/usr/bin/env python3
"""Associate TUM rgb.txt and depth.txt by nearest timestamp (same logic as TUM associate.py, max_difference 0.02 s)."""
import sys

def read(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        p = line.split()
        out[float(p[0])] = p[1:]
    return out

rgb, depth = read(sys.argv[1]), read(sys.argv[2])
max_diff = 0.02
cands = sorted((abs(a - b), a, b) for a in rgb for b in depth if abs(a - b) < max_diff)
used_a, used_b, matches = set(), set(), []
for _, a, b in cands:
    if a in used_a or b in used_b:
        continue
    used_a.add(a); used_b.add(b); matches.append((a, b))
for a, b in sorted(matches):
    print("%f %s %f %s" % (a, " ".join(rgb[a]), b, " ".join(depth[b])))
