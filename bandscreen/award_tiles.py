#!/usr/bin/env python3
"""award_tiles.py <award_ref_tifxyz> <rows r0:r1> <cols c0:c1> <iso_band_dir> <keep.txt> <key.tsv> [--max-d 15]
                  [--min-share 0.5] [--min-xfrac 0.5] [--order S]
Award-tile rule of the band screen's known-answer checks: which review tiles show a known (awarded) text region?
Uses only meshes and key.tsv (no grades), so it is fixed before any review grade is read.
  1. Reference = the valid nodes of <award_ref_tifxyz> in grid rows r0:r1, cols c0:c1 (e.g. the winner's mesh nodes
     under the awarded letters).
  2. For every kept iso winding in <iso_band_dir>: the nearest winding node (3D) of every reference node.
  3. Award winding = the ONE kept winding with the largest share of reference nodes within --max-d voxels (ties: lower
     median distance); the check is VALID only if that share >= --min-share. Neighbouring windings of a spiral fit
     can lie within 10 voxels of the award sheet, so a single winding is picked rather than every winding that touches it.
     An INVALID result means the band's fit does not follow the award sheet there: a review negative on such a band
     says nothing about the screen's sensitivity.
  4. Award bbox = 2nd-98th percentile of the matched winding grid rows/cols, in render px (grid index / meta scale).
  5. Award tiles = key.tsv rows of kind 'map' whose source is <award winding>_<order> and that hold >= --min-xfrac
     of the award bbox x-extent and overlap its y-extent (a text row is about half a tile high, so the share of the
     AWARD extent a tile holds is measured, not tile-area overlap).
Prints one JSON object: n_ref, valid, award_windings, award_tiles, codes (comma list for screen_score.py --positive)
and the five windings with the largest share (top_share).
"""
import argparse, json, os
import numpy as np, tifffile
from scipy.spatial import cKDTree


def load(d):
    G = np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'xyz'], -1).astype(np.float64)
    return G, json.load(open(f'{d}/meta.json'))


def main():
    ap = argparse.ArgumentParser()
    for k in ('ref', 'rows', 'cols', 'band', 'keep', 'key'): ap.add_argument(k)
    ap.add_argument('--max-d', type=float, default=15.0); ap.add_argument('--min-share', type=float, default=0.5)
    ap.add_argument('--min-xfrac', type=float, default=0.5); ap.add_argument('--order', default='S')
    a = ap.parse_args()
    R, _ = load(a.ref)
    r0, r1 = map(int, a.rows.split(':')); c0, c1 = map(int, a.cols.split(':'))
    P = R[r0:r1, c0:c1].reshape(-1, 3); P = P[P[:, 2] > 0]
    keep = [l.strip() for l in open(a.keep) if l.strip()]
    per, award = {}, {}
    for w in keep:
        d = os.path.join(a.band, w)
        if not os.path.exists(f'{d}/meta.json'): continue
        Tg, tm = load(d); v = Tg[..., 2] > 0
        if not v.any(): continue
        idx = np.argwhere(v); dist, k = cKDTree(Tg[v]).query(P)
        ok = dist <= a.max_d; share = float(ok.mean())
        per[w] = dict(share=round(share, 4), median_d=round(float(np.median(dist)), 2))
        if ok.sum():
            sc = float(tm.get('scale', [1.0])[0]); rc = idx[k[ok]]
            lo = np.percentile(rc, 2, axis=0); hi = np.percentile(rc, 98, axis=0)
            per[w].update(px_x=[float(lo[1] / sc), float(hi[1] / sc)], px_y=[float(lo[0] / sc), float(hi[0] / sc)])
    if per:
        best = sorted(per.items(), key=lambda kv: (-kv[1]['share'], kv[1]['median_d']))[0]
        if best[1]['share'] >= a.min_share: award[best[0]] = best[1]
    tiles = []
    for line in open(a.key):
        f = line.rstrip('\n').split('\t')
        if f[0] == 'code' or len(f) < 7 or f[2] != 'map': continue
        w, o = f[1].rsplit('_', 1)
        if o != a.order or w not in award: continue
        x0, y0, x1, y1 = map(float, f[3:7]); b = award[w]
        ix = max(0.0, min(x1, b['px_x'][1]) - max(x0, b['px_x'][0])); iy = max(0.0, min(y1, b['px_y'][1]) - max(y0, b['px_y'][0]))
        xf = ix / max(1.0, b['px_x'][1] - b['px_x'][0])
        if xf >= a.min_xfrac and iy > 0: tiles.append(dict(code=f[0], source=f[1], xfrac=round(xf, 3)))
    top = sorted(per.items(), key=lambda kv: -kv[1]['share'])[:5]
    print(json.dumps(dict(n_ref=int(len(P)), valid=bool(award), award_windings=award, award_tiles=tiles,
                          codes=','.join(t['code'] for t in tiles), top_share=dict(top)), indent=1))


if __name__ == '__main__':
    main()
