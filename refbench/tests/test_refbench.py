#!/usr/bin/env python3
"""Synthetic known-answer tests for refbench (CPU, ~10-30 s): python3 refbench/tests/test_refbench.py

1. shift_mesh.py moves a curved synthetic tifxyz (a cylinder patch, radius 1500 voxels, 20-voxel grid like VC3D
   segments) by a constant D along its normals; surf_dist.py reads D back as signed median -D (|error| <= 0.02 voxel)
   with full coverage, for D in {0.5, 1.0, -2.0}; a zero shift reads 0.
2. A smooth random field (amplitude 3 voxels) reads back as median |d| within 0.1 voxel of the median |field| over the
   reference region's nodes.
3. dist_map.py runs on the same pair and its whole-region median agrees with surf_dist.py within 0.02 voxel.
"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np, tifffile

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def write_mesh(d, G):
    os.makedirs(d, exist_ok=True)
    for k, c in enumerate('xyz'):
        tifffile.imwrite(f'{d}/{c}.tif', G[..., k].astype(np.float32))
    P = G[G[..., 2] > 0]
    json.dump(dict(format='tifxyz', type='seg', uuid=os.path.basename(d), scale=[0.05, 0.05],
                   bbox=[P.min(0).tolist(), P.max(0).tolist()]), open(f'{d}/meta.json', 'w'))


def cylinder(H=30, W=60, R=1500.0, step=20.0):
    r = np.arange(H) * step; th = np.arange(W) * step / R
    G = np.zeros((H, W, 3))
    G[..., 0] = 3000 + R * np.cos(th)[None, :]
    G[..., 1] = 3000 + R * np.sin(th)[None, :]
    G[..., 2] = 5000 + r[:, None]
    G[0, :5] = -1.0      # a few invalid nodes, as real meshes have
    return G


def run(*args):
    out = subprocess.run([PY, *args], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout


def main():
    tmp = tempfile.mkdtemp(prefix='refbench_test_')
    ref = f'{tmp}/ref'; write_mesh(ref, cylinder())
    rows, cols = '5:25', '5:55'
    for D in (0.0, 0.5, 1.0, -2.0):
        tgt = f'{tmp}/sh{D:+.1f}'
        run(f'{KIT}/shift_mesh.py', ref, tgt, '--const', str(D))
        r = json.loads(run(f'{KIT}/surf_dist.py', ref, rows, cols, tgt))
        err = abs(r['signed_median'] + D)
        print(f'const shift {D:+.1f}: signed median {r["signed_median"]:+.4f} |d| median {r["median_abs"]:.4f} '
              f'coverage {r["coverage"]:.3f} -> error {err:.4f}')
        assert err <= 0.02 and abs(r['median_abs'] - abs(D)) <= 0.02 and r['coverage'] > 0.99, r
    tgt = f'{tmp}/field'
    sh = json.loads(run(f'{KIT}/shift_mesh.py', ref, tgt, '--field-amp', '3', '--field-sigma', '4', '--seed', '1'))
    G = np.stack([tifffile.imread(f'{ref}/{c}.tif') for c in 'xyz'], -1)
    T = np.stack([tifffile.imread(f'{tgt}/{c}.tif') for c in 'xyz'], -1)
    mov = np.linalg.norm(T.astype(np.float64) - G, axis=-1)[5:25, 5:55]
    r = json.loads(run(f'{KIT}/surf_dist.py', ref, rows, cols, tgt))
    print(f'field shift amp 3 (|off| max {sh["off_abs_max"]:.2f}): |d| median {r["median_abs"]:.4f} vs node |field| median '
          f'{np.median(mov):.4f}, coverage {r["coverage"]:.3f}')
    assert abs(r['median_abs'] - np.median(mov)) <= 0.1 and r['coverage'] > 0.99, r
    run(f'{KIT}/dist_map.py', ref, rows, cols, f'{tmp}/map', tgt)
    m = json.load(open(f'{tmp}/map.json'))['targets'][tgt]
    print(f'dist_map whole-region |d| median {m["median_abs"]} vs surf_dist {r["median_abs"]:.4f}')
    assert abs(m['median_abs'] - r['median_abs']) <= 0.02 and os.path.getsize(f'{tmp}/map.png') > 0, m
    shutil.rmtree(tmp, ignore_errors=True)
    print('refbench tests ok')


if __name__ == '__main__':
    main()
