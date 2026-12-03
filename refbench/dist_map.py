#!/usr/bin/env python3
"""dist_map.py <ref tifxyz> <rows r0:r1> <cols c0:c1> <out prefix> <tgt1> [<tgt2> ...]
Diagnostic for REF (2026-11-27): per-sample signed point-to-plane distance of each target to the reference region (same
recipe as surf_dist.py, step 1), mapped back onto the densified reference grid, summarised per block of 2 x 10 reference
nodes (rows x cols). Writes <prefix>.json (per-target block medians of |d| and signed d, plus whole-region numbers) and
<prefix>.png (one row per target: signed d clipped to +-5 vox, grey = uncovered).
"""
import sys, json
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from surf_dist import load, densify, normals


def signed(Rd, Rok, T, ts, margin=40.0):
    P = Rd[Rok]; lo = P.min(0) - margin; hi = P.max(0) + margin
    inb = (T[..., 2] > 0) & np.all((T >= lo) & (T <= hi), -1)
    rr, cc = np.where(inb); tr0, tr1 = max(rr.min() - 1, 0), min(rr.max() + 2, T.shape[0]); tc0, tc1 = max(cc.min() - 1, 0), min(cc.max() + 2, T.shape[1])
    ft = max(1, int(round(1.0 / ts)))
    Td, Tok = densify(T[tr0:tr1, tc0:tc1], ft); Tn = normals(Td); Tok2 = ndimage.binary_erosion(Tok, iterations=1)
    Q = Td[Tok2]; N = Tn[Tok2]
    dist, k = cKDTree(Q).query(P)
    s = np.sum((P - Q[k]) * N[k], 1); cov = dist <= np.abs(s) + 2.0
    M = np.full(Rok.shape, np.nan); v = np.where(cov, s, np.nan); M[Rok] = v
    return M


def main():
    ref, rows, cols, pre = sys.argv[1:5]; tg = sys.argv[5:]
    R, rs = load(ref); r0, r1 = map(int, rows.split(':')); c0, c1 = map(int, cols.split(':'))
    fr = max(1, int(round(1.0 / rs))); Rd, Rok = densify(R[r0:r1, c0:c1], fr)
    out = dict(ref=ref, rows=rows, cols=cols, factor=fr, block_nodes=[2, 10], targets={})
    ims = []
    for t in tg:
        T, ts = load(t); M = signed(Rd, Rok, T, ts)
        br, bc = 2 * fr, 10 * fr; H, W = M.shape
        blocks = []
        for i in range(0, H, br):
            row = []
            for j in range(0, W, bc):
                b = M[i:i + br, j:j + bc]; b = b[np.isfinite(b)]
                row.append([round(float(np.median(np.abs(b))), 2), round(float(np.median(b)), 2)] if b.size > 0.3 * br * bc else None)
            blocks.append(row)
        f = M[np.isfinite(M)]
        out['targets'][t] = dict(median_abs=round(float(np.median(np.abs(f))), 3), signed_median=round(float(np.median(f)), 3),
                                 coverage=round(float(np.isfinite(M).sum() / Rok.sum()), 4), blocks_abs_signed=blocks)
        im = np.full(M.shape + (3,), 128, np.uint8); z = np.clip(np.nan_to_num(M) / 5.0, -1, 1); ok = np.isfinite(M)
        im[..., 0] = np.where(ok, (127 + 128 * np.clip(z, 0, 1)).astype(np.uint8), 128)
        im[..., 2] = np.where(ok, (127 + 128 * np.clip(-z, 0, 1)).astype(np.uint8), 128)
        im[..., 1] = np.where(ok, (127 * (1 - np.abs(z))).astype(np.uint8) + 0, 128)
        ims.append(im[::2, ::2]); ims.append(np.full((6, im[::2, ::2].shape[1], 3), 255, np.uint8))
        print(t, out['targets'][t]['median_abs'], out['targets'][t]['signed_median'], flush=True)
    Image.fromarray(np.concatenate(ims, 0)).save(pre + '.png')
    json.dump(out, open(pre + '.json', 'w'))


if __name__ == '__main__':
    main()
