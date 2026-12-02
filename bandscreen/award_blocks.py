#!/usr/bin/env python3
"""award_blocks.py <award_ref_tifxyz> <r0:r1> <c0:c1> <iso_band_dir> <keep.txt>
Descriptive companion of award_tiles.py for a band whose fit does not follow the award sheet: for every reference node the
nearest kept winding (3D nearest node) and its distance; prints the distance percentiles, the share within 15 voxels, and
per 15-row x 20-col block of the reference grid the most common nearest winding and its median distance. A sheet-faithful
band shows one winding over all blocks at a few voxels; a band that misses the sheet shows changing windings and large
distances."""
import sys, os, numpy as np, tifffile
from scipy.spatial import cKDTree
ld = lambda d: np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'xyz'], -1).astype(float)
R = ld(sys.argv[1]); r0, r1 = map(int, sys.argv[2].split(':')); c0, c1 = map(int, sys.argv[3].split(':'))
sub = R[r0:r1, c0:c1]; V = sub[..., 2] > 0; P = sub[V]
best = np.full(len(P), 1e9); bw = np.full(len(P), -1)
for w in [l.strip() for l in open(sys.argv[5]) if l.strip()]:
    G = ld(os.path.join(sys.argv[4], w)); Q = G[G[..., 2] > 0]
    d, _ = cKDTree(Q).query(P); m = d < best; best[m] = d[m]; bw[m] = int(w[1:])
print('nodes', len(P), 'min-dist p10/50/90', np.percentile(best, [10, 50, 90]).round(1), 'frac<=15', round(float((best <= 15).mean()), 3))
W = np.full(V.shape, -1); W[V] = bw; D = np.full(V.shape, np.nan); D[V] = best
for a in range(0, r1 - r0, 15):
    cells = []
    for b in range(0, c1 - c0, 20):
        w = W[a:a + 15, b:b + 20]; ok = w >= 0
        cells.append('w%03d/%3.0f' % (np.bincount(w[ok]).argmax(), np.nanmedian(D[a:a + 15, b:b + 20])) if ok.any() else '   -/  -')
    print('rows %d-%d' % (r0 + a, r0 + a + 15), ' '.join(cells))
