#!/usr/bin/env python3
"""ATE RMSE (TUM benchmark style): associate estimated and ground-truth poses by timestamp
(max 0.02 s), align with a rigid-body Horn/Umeyama transform (no scale), report RMSE in m."""
import sys
import numpy as np

def read(path):
    d = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        p = [float(x) for x in line.replace(',', ' ').split()]
        d[p[0]] = np.array(p[1:4])
    return d

gt, est = read(sys.argv[1]), read(sys.argv[2])
gts = np.array(sorted(gt))
pairs = []
for t in sorted(est):
    i = np.searchsorted(gts, t)
    best = min((abs(gts[j] - t), gts[j]) for j in (i - 1, i) if 0 <= j < len(gts))
    if best[0] < 0.02:
        pairs.append((t, best[1]))
if len(pairs) < 3:
    print("ATE: too few matches (%d)" % len(pairs)); sys.exit(2)
E = np.array([est[a] for a, _ in pairs]).T
G = np.array([gt[b] for _, b in pairs]).T
me, mg = E.mean(1, keepdims=True), G.mean(1, keepdims=True)
U, _, Vt = np.linalg.svd((G - mg) @ (E - me).T)
S = np.eye(3)
if np.linalg.det(U) * np.linalg.det(Vt) < 0:
    S[2, 2] = -1
R = U @ S @ Vt
t = mg - R @ me
err = np.linalg.norm(R @ E + t - G, axis=0)
print("ATE pairs: %d" % len(pairs))
print("ATE RMSE: %.4f m  mean %.4f m  median %.4f m  max %.4f m" % (
    np.sqrt((err ** 2).mean()), err.mean(), np.median(err), err.max()))
