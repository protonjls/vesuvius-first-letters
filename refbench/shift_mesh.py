#!/usr/bin/env python3
"""shift_mesh.py <in tifxyz> <out tifxyz> [--const D] [--field-amp A --field-sigma S --seed K]

Known-answer perturbation of a tifxyz mesh: every valid node moves along its grid normal n = d/dcol x d/drow (the same
orientation surf_dist.py uses) by
    D                                    (--const, voxels), plus
    A * f(row, col)                      (--field-amp, voxels), f = Gaussian-smoothed white noise (sigma S grid nodes,
                                          seed K) rescaled so that max |f| over valid nodes = 1.
A refiner started from the output should move it back onto the input. surf_dist.py <in> ... <out> reads a constant shift
back as signed median -D (|D| within ~0.01 voxel on a smooth mesh; the shipped tests and demo_0211.sh check this).
Invalid nodes (z <= 0) stay as they are. meta.json is copied with a 'shift' record added.
"""
import argparse, json, os
import numpy as np, tifffile
from scipy import ndimage


def node_normals(G, valid):
    if not valid.all():   # fill invalid nodes with the nearest valid node so border normals use one-sided differences
        _, ind = ndimage.distance_transform_edt(~valid, return_indices=True)
        G = G[ind[0], ind[1]]
    dc = np.gradient(G, axis=1); dr = np.gradient(G, axis=0); n = np.cross(dc, dr)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)


def smooth_field(shape, valid, sigma, seed):
    f = ndimage.gaussian_filter(np.random.default_rng(seed).standard_normal(shape), sigma, mode='reflect')
    m = np.abs(f[valid]).max() if valid.any() else 1.0
    return f / max(m, 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--const', type=float, default=0.0)
    ap.add_argument('--field-amp', type=float, default=0.0); ap.add_argument('--field-sigma', type=float, default=10.0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    G = np.stack([tifffile.imread(f'{a.inp}/{c}.tif') for c in 'xyz'], -1).astype(np.float64)
    valid = G[..., 2] > 0
    off = np.full(valid.shape, a.const)
    if a.field_amp:
        off = off + a.field_amp * smooth_field(valid.shape, valid, a.field_sigma, a.seed)
    n = node_normals(G, valid)
    H = np.where(valid[..., None], G + off[..., None] * n, G)
    os.makedirs(a.out, exist_ok=True)
    for k, c in enumerate('xyz'):
        tifffile.imwrite(f'{a.out}/{c}.tif', H[..., k].astype(np.float32))
    meta = json.load(open(f'{a.inp}/meta.json'))
    P = H[valid]
    meta['bbox'] = [P.min(0).tolist(), P.max(0).tolist()]
    meta['shift'] = dict(src=os.path.basename(a.inp.rstrip('/')), const=a.const, field_amp=a.field_amp,
                         field_sigma=a.field_sigma, seed=a.seed,
                         off_median=float(np.median(off[valid])), off_abs_max=float(np.abs(off[valid]).max()))
    json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1)
    print(json.dumps(meta['shift']))


if __name__ == '__main__':
    main()
