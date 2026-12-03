#!/usr/bin/env python3
"""surf_dist.py <ref tifxyz> <rows r0:r1> <cols c0:c1> <tgt tifxyz> [--step 1] [--margin 40] [--json out.json]

Sub-voxel surface-to-surface distance (method track REF, 2026-11-26).
Both meshes are treated as the surfaces the renderer sees: bilinear interpolation of their grid nodes.
1. Reference samples: the ref grid region rows r0:r1, cols c0:c1, densified bilinearly to ~--step voxel spacing
   (cells with 4 valid corners only).
2. Target: nodes within the samples' bbox +- margin, densified to ~--step voxels; per dense node a unit normal
   n = d/dcol x d/drow (grid derivatives).
3. For every ref sample p: nearest dense target node q (KD-tree); signed distance d = dot(p - q, n_q) (point-to-plane,
   error ~ step^2 / (2 R) from curvature, negligible at step 1) and Euclidean |p - q|.
Reports median |d|, signed median, percentiles, fractions within 0.5/1/2 vox, and coverage = share of samples with
Euclidean nearest <= 3 * step + |d| guard (samples whose nearest target point is the target's border are counted as
uncovered: |p - q| > |d| + 2 * step).
"""
import argparse, json, sys
import numpy as np, tifffile
from scipy import ndimage
from scipy.spatial import cKDTree


def load(d):
    G = np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'xyz'], -1).astype(np.float64)
    m = json.load(open(f'{d}/meta.json'))
    return G, float(m.get('scale', [1.0])[0])


def densify(G, f):
    """bilinear upsample of grid G (H, W, 3) by integer factor f; returns (h, w, 3) and validity (h, w)."""
    H, W = G.shape[:2]
    V = (G[..., 2] > 0).astype(np.float64)
    u = np.arange(0, H - 1 + 1e-9, 1.0 / f); v = np.arange(0, W - 1 + 1e-9, 1.0 / f)
    uu, vv = np.meshgrid(u, v, indexing='ij'); co = np.stack([uu, vv])
    D = np.stack([ndimage.map_coordinates(np.where(V > 0, G[..., k], 0.0), co, order=1) for k in range(3)], -1)
    ok = ndimage.map_coordinates(V, co, order=1) > 0.999
    return D, ok


def normals(D):
    dc = np.gradient(D, axis=1); dr = np.gradient(D, axis=0)
    n = np.cross(dc, dr); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('ref'); ap.add_argument('rows'); ap.add_argument('cols'); ap.add_argument('tgt')
    ap.add_argument('--step', type=float, default=1.0); ap.add_argument('--margin', type=float, default=40.0)
    ap.add_argument('--json', default=''); a = ap.parse_args()
    R, rs = load(a.ref); T, ts = load(a.tgt)
    r0, r1 = map(int, a.rows.split(':')); c0, c1 = map(int, a.cols.split(':'))
    fr = max(1, int(round(1.0 / (rs * a.step)))); ft = max(1, int(round(1.0 / (ts * a.step))))
    Rd, Rok = densify(R[r0:r1, c0:c1], fr); P = Rd[Rok]
    lo = P.min(0) - a.margin; hi = P.max(0) + a.margin
    inb = (T[..., 2] > 0) & np.all((T >= lo) & (T <= hi), -1)
    if not inb.any():
        print(json.dumps(dict(error='target has no nodes near the reference region'))); return
    rr, cc = np.where(inb); tr0, tr1 = max(rr.min() - 1, 0), min(rr.max() + 2, T.shape[0]); tc0, tc1 = max(cc.min() - 1, 0), min(cc.max() + 2, T.shape[1])
    Td, Tok = densify(T[tr0:tr1, tc0:tc1], ft); Tn = normals(Td)
    # drop dense nodes next to invalid ones (normals from gradient are wrong there)
    Tok2 = ndimage.binary_erosion(Tok, iterations=1)
    Q = Td[Tok2]; N = Tn[Tok2]
    dist, k = cKDTree(Q).query(P)
    s = np.sum((P - Q[k]) * N[k], 1)
    cov = dist <= np.abs(s) + 2.0 * a.step
    sa = np.abs(s[cov]); sc = s[cov]
    out = dict(ref=a.ref, rows=a.rows, cols=a.cols, tgt=a.tgt, step=a.step, n=int(len(P)), coverage=float(cov.mean()),
               median_abs=float(np.median(sa)), signed_median=float(np.median(sc)), mean_signed=float(sc.mean()),
               p10_signed=float(np.percentile(sc, 10)), p90_signed=float(np.percentile(sc, 90)), p90_abs=float(np.percentile(sa, 90)),
               frac_le_0p5=float((sa <= 0.5).mean()), frac_le_1=float((sa <= 1).mean()), frac_le_2=float((sa <= 2).mean()),
               euclid_median=float(np.median(dist)), tgt_grid_rows=[int(tr0), int(tr1)], tgt_grid_cols=[int(tc0), int(tc1)])
    print(json.dumps(out))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
