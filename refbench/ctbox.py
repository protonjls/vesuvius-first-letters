#!/usr/bin/env python3
"""ctbox.py: fetch and load a voxel box of a public zarr v2 array (S3 https, dimension_separator '/'), and sample it
trilinearly (method track REF, 2026-11-26). Stdlib download (threads), zarr 2 local DirectoryStore for decoding.

    python ctbox.py fetch <array_url> <local_dir> z0 z1 y0 y1 x0 x1 [threads]
    (python API) fetch(url, local, box); load(local, box) -> uint8 (z, y, x); sample(vol, box, pts_xyz) -> float32
Missing chunks (404) read as fill_value. Boxes are [lo, hi) in level-0 voxels; pts are (N, 3) xyz (tifxyz order).
"""
import os, sys, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def _get(u, tries=6):
    for t in range(tries):
        try:
            with urllib.request.urlopen(u, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(1 + 2 * t)
        except Exception:
            time.sleep(1 + 2 * t)
    raise RuntimeError(f'failed {u}')


def fetch(url, local, box, threads=32):
    url = url.rstrip('/')
    os.makedirs(local, exist_ok=True)
    za = json.loads(_get(f'{url}/.zarray'))
    open(f'{local}/.zarray', 'w').write(json.dumps(za))
    cz, cy, cx = za['chunks']; z0, z1, y0, y1, x0, x1 = box
    keys = [(a, b, c) for a in range(z0 // cz, (z1 - 1) // cz + 1) for b in range(y0 // cy, (y1 - 1) // cy + 1)
            for c in range(x0 // cx, (x1 - 1) // cx + 1)]
    nb = [0, 0]

    def one(k):
        p = f'{local}/{k[0]}/{k[1]}/{k[2]}'
        if os.path.exists(p):
            return
        d = _get(f'{url}/{k[0]}/{k[1]}/{k[2]}')
        if d is None:
            nb[1] += 1; return
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p + '.part', 'wb').write(d); os.replace(p + '.part', p); nb[0] += len(d)
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, keys))
    return dict(chunks=len(keys), bytes=nb[0], missing=nb[1])


def load(local, box):
    import zarr
    a = zarr.open(zarr.DirectoryStore(local), mode='r')
    z0, z1, y0, y1, x0, x1 = box
    return np.asarray(a[z0:z1, y0:y1, x0:x1])


def sample(vol, box, pts, order=1):
    """trilinear sample of vol (box origin box[0],box[2],box[4]) at xyz points; outside -> nan."""
    from scipy import ndimage
    z0, _, y0, _, x0, _ = box
    c = np.stack([pts[..., 2] - z0, pts[..., 1] - y0, pts[..., 0] - x0]).reshape(3, -1)
    out = ndimage.map_coordinates(vol, c, order=order, mode='constant', cval=np.nan if vol.dtype.kind == 'f' else 0,
                                  output=np.float32)
    bad = np.any((c < 0) | (c > (np.array(vol.shape)[:, None] - 1)), 0)
    out[bad] = np.nan
    return out.reshape(pts.shape[:-1])


if __name__ == '__main__':
    if sys.argv[1] == 'fetch':
        url, local = sys.argv[2], sys.argv[3]; box = list(map(int, sys.argv[4:10]))
        th = int(sys.argv[10]) if len(sys.argv) > 10 else 32
        print(json.dumps(fetch(url, local, box, th)))
