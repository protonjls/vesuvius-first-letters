#!/usr/bin/env python3
"""frame_sign.py <umbilicus.json> <tifxyz_dir> [<tifxyz_dir> ...]
Geometric frame of a tifxyz mesh relative to the scroll axis: grid normal n = d(xyz)/dcol x d(xyz)/drow at every valid node
(np.gradient on x/y/z.tif), radial = node - umbilicus(z) in the xy plane; prints per mesh the fraction of valid nodes with
dot(n, radial) > 0 and the sign of its median (+1 = grid normal points away from the umbilicus). VC3D layer offsets follow the
grid normal, so meshes with the same sign get the same Studio layer order (see README, 'Depth order').
"""
import json, sys
import numpy as np
import tifffile


def umb(path):
    cp = json.load(open(path))['control_points']
    cp = sorted(cp, key=lambda c: c['z'])
    z = np.array([c['z'] for c in cp], float)
    return z, np.array([c['x'] for c in cp], float), np.array([c['y'] for c in cp], float)


def main():
    uz, ux, uy = umb(sys.argv[1])
    for d in sys.argv[2:]:
        x, y, z = (tifffile.imread(f'{d}/{c}.tif').astype(np.float64) for c in 'xyz')
        valid = (z > 0) & (x > 0) & (y > 0)
        for a in (x, y, z):
            a[~valid] = np.nan
        P = np.stack([x, y, z], -1)
        dr = np.gradient(P, axis=0)  # along rows
        dc = np.gradient(P, axis=1)  # along cols
        n = np.cross(dc, dr)
        cx = np.interp(z, uz, ux); cy = np.interp(z, uz, uy)
        rad = np.stack([x - cx, y - cy, np.zeros_like(x)], -1)
        dot = (n * rad).sum(-1)
        ok = np.isfinite(dot)
        fpos = float((dot[ok] > 0).mean())
        print(json.dumps(dict(mesh=d, nodes=int(ok.sum()), frac_pos=round(fpos, 4), sign=1 if np.median(dot[ok]) > 0 else -1)))


if __name__ == '__main__':
    main()
