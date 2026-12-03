#!/usr/bin/env python3
"""dev_eval.py --v9 <v9 tifxyz> <init tifxyz> <cand tifxyz> [...more cands] -- dev-region distances to v9 (never the award crop).
v9 = the hand-refined PHerc0211 mesh of the awarded region (public: PHerc0211/segments/20261028201525-crop1711-lines123-v9;
demo_0211.sh downloads it). Distances use surf_dist.py's recipe (1-voxel bilinear samples of v9, point-to-plane to the
candidate's densified surface).
Regions (v9 grid): devL = rows 32:64 cols 0:92 (left of the award crop; init on the same sheet);
devTB = rows 0:32 and 64:87, all cols, restricted to samples where the INIT lies within 6 vox (same sheet), fixed mask.
Prints per surface and region: n, median |d|, signed median, p90 |d|, frac <= 0.5 / 1.
"""
import sys, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from surf_dist import load, densify, normals
from scipy.spatial import cKDTree
REG = {'devL': [(32, 64, 0, 92)], 'devTB': [(0, 32, 0, 301), (64, 87, 0, 301)]}


def dists(R, rs, boxes, tgt):
    T, ts = load(tgt)
    P = []
    for r0, r1, c0, c1 in boxes:
        Rd, ok = densify(R[r0:r1, c0:c1], int(round(1 / rs))); P.append(Rd[ok])
    P = np.concatenate(P)
    lo = P.min(0) - 40; hi = P.max(0) + 40
    inb = (T[..., 2] > 0) & np.all((T >= lo) & (T <= hi), -1)
    rr, cc = np.where(inb); T = T[max(rr.min() - 1, 0):rr.max() + 2, max(cc.min() - 1, 0):cc.max() + 2]
    from scipy import ndimage
    Td, Tok = densify(T, int(round(1 / ts))); Tn = normals(Td); Tok = ndimage.binary_erosion(Tok)
    Q = Td[Tok]; N = Tn[Tok]; d, k = cKDTree(Q).query(P, distance_upper_bound=30.0)
    fin = np.isfinite(d); k = np.where(fin, k, 0)
    s = np.where(fin, np.sum((P - Q[k]) * N[k], 1), 99.0); cov = fin & (d <= np.abs(s) + 2.0)
    return s, cov


def summ(s):
    a = np.abs(s)
    return dict(n=int(len(s)), med_abs=round(float(np.median(a)), 3), signed=round(float(np.median(s)), 3), p90=round(float(np.percentile(a, 90)), 3),
                le05=round(float((a <= 0.5).mean()), 3), le1=round(float((a <= 1).mean()), 3), mad=round(float(np.median(np.abs(s - np.median(s)))), 3))


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--v9', required=True); ap.add_argument('init'); ap.add_argument('cands', nargs='*')
    a = ap.parse_args()
    R, rs = load(a.v9)
    init = a.init; cands = a.cands
    out = {}
    for reg, boxes in REG.items():
        s0, c0 = dists(R, rs, boxes, init)
        m = c0 & (np.abs(s0) <= 6) if reg == 'devTB' else c0
        out[reg] = {'init': summ(s0[m]), 'mask_n': int(m.sum()), 'mask_share': round(float(m.mean()), 3)}
        for c in cands:
            s1, c1 = dists(R, rs, boxes, c)
            mm = m & c1
            out[reg][os.path.basename(c.rstrip('/'))] = dict(summ(s1[mm]), cov=round(float(mm.sum() / max(m.sum(), 1)), 3))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
