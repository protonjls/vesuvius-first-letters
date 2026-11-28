"""Snap a tifxyz mesh onto the nearest predicted papyrus sheet along its normals: each vertex moves along its normal to the
nearest above-threshold run of the surface prediction, with outlier rejection and smoothing (max_off 15, jump 6, sigma 1).

Input profile stack: vc_render_tifxyz of the surface-prediction zarr (e.g. m7 L0 th0.2) over the mesh with
--num-slices 2*max_off+1 --slice-step 1 at grid resolution (--scale = mesh scale), saved as a (L, H, W) uint8 .npy.
Layer k samples the prediction at offset (k - max_off) along the renderer's normal, so the snapped vertex is
    P' = P + off * n_render.
n_render's sign is not read from VC3D: --normal-sign (+1/-1) sets it relative to n = d/dcol x d/drow (normalised,
grid derivatives); verify with --check on a re-render of the snapped mesh (median |re-snap offset| must be ~0;
a wrong sign roughly doubles it).

    python snap.py snap  <mesh_dir> <profiles.npy> <out_mesh_dir> [--max-off 15 --jump 6 --sigma 1 --thr 127 --normal-sign 1]
    python snap.py check <profiles_after.npy> [--max-off 15 --thr 127]      (stats of offsets on an already snapped mesh)
"""
import argparse, json, os, shutil, sys
import numpy as np
import tifffile
from scipy import ndimage


def nearest_run_centre(prof, max_off, thr):
    """prof (L, H, W) -> offsets (H, W) float (nan where no sheet), centre of the above-threshold run nearest 0."""
    L = prof.shape[0]
    on = prof > thr
    offs = np.arange(L, dtype=np.float32) - max_off
    H, W = prof.shape[1:]
    out = np.full((H, W), np.nan, np.float32)
    any_on = on.any(0)
    # run labelling along the depth axis: a run starts where on[k] and not on[k-1]
    start = on & ~np.concatenate([np.zeros((1, H, W), bool), on[:-1]], 0)
    run_id = np.cumsum(start, 0) * on              # 1..n per pixel, 0 = off
    nruns = run_id.max(0)
    best_d = np.full((H, W), np.inf, np.float32)
    for r in range(1, int(nruns.max()) + 1 if nruns.size else 1):
        m = run_id == r
        cnt = m.sum(0)
        has = cnt > 0
        if not has.any():
            continue
        centre = (m * offs[:, None, None]).sum(0) / np.maximum(cnt, 1)
        d = np.abs(centre)
        better = has & (d < best_d)
        best_d[better] = d[better]
        out[better] = centre[better]
    out[~any_on] = np.nan
    return out


def regularise(off, jump, sigma):
    """Reject offsets differing from their 3x3 nan-median by > jump, then nan-aware Gaussian smoothing."""
    pad = np.pad(off, 1, constant_values=np.nan)
    H, W = off.shape
    stack = np.stack([pad[i:i + H, j:j + W] for i in range(3) for j in range(3)], 0)
    with np.errstate(all='ignore'):
        med = np.nanmedian(stack, 0)
    keep = np.isfinite(off) & np.isfinite(med) & (np.abs(off - med) <= jump)
    v = np.where(keep, off, 0.0).astype(np.float64)
    w = keep.astype(np.float64)
    vs = ndimage.gaussian_filter(v, sigma, mode='nearest')
    ws = ndimage.gaussian_filter(w, sigma, mode='nearest')
    sm = np.where(ws > 1e-3, vs / np.maximum(ws, 1e-12), np.nan)
    # fill the rest by wider normalised convolution, then 0 (vertex not moved)
    vs2 = ndimage.gaussian_filter(v, 4 * sigma, mode='nearest')
    ws2 = ndimage.gaussian_filter(w, 4 * sigma, mode='nearest')
    fill = np.where(ws2 > 1e-3, vs2 / np.maximum(ws2, 1e-12), 0.0)
    res = np.where(np.isfinite(sm), sm, fill)
    return res.astype(np.float32), keep


def normals(x, y, z, valid):
    P = np.stack([x, y, z], -1).astype(np.float64)
    dc = np.gradient(P, axis=1)
    dr = np.gradient(P, axis=0)
    n = np.cross(dc, dr)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(nn, 1e-9)
    n[~valid] = 0
    return n


def to_grid(a, H, W):
    """Resample a (h, w) map onto the (H, W) mesh grid by nearest index (render size may differ by rounding)."""
    h, w = a.shape
    if (h, w) == (H, W):
        return a
    ri = np.minimum((np.arange(H) * h / H).astype(int), h - 1)
    ci = np.minimum((np.arange(W) * w / W).astype(int), w - 1)
    return a[np.ix_(ri, ci)]


def cmd_snap(a):
    x, y, z = [tifffile.imread(os.path.join(a.mesh, c + '.tif')).astype(np.float32) for c in 'xyz']
    valid = (x != -1) & np.isfinite(x)
    H, W = x.shape
    prof = np.load(a.profiles, mmap_mode='r')
    assert prof.shape[0] == 2 * a.max_off + 1, f'profile depth {prof.shape[0]} != 2*max_off+1'
    off_r = nearest_run_centre(np.asarray(prof), a.max_off, a.thr)
    off = to_grid(off_r, H, W)
    off[~valid] = np.nan
    raw_frac = float(np.isfinite(off)[valid].mean()) if valid.any() else 0.0
    sm, keep = regularise(off, a.jump, a.sigma)
    sm[~valid] = 0
    n = normals(x, y, z, valid) * a.normal_sign
    P = np.stack([x, y, z], -1) + sm[..., None] * n
    os.makedirs(a.out, exist_ok=True)
    for i, c in enumerate('xyz'):
        arr = np.where(valid, P[..., i], -1).astype(np.float32)
        tifffile.imwrite(os.path.join(a.out, c + '.tif'), arr)
    meta = json.load(open(os.path.join(a.mesh, 'meta.json')))
    meta['source'] = (str(meta.get('source', '')) + ' + bandscreen/snap.py (offset along normal to nearest predicted sheet, '
                      'regularised)').strip(' +')
    stats = {'max_off': a.max_off, 'jump': a.jump, 'sigma': a.sigma, 'thr': a.thr, 'normal_sign': a.normal_sign,
             'frac_raw_found': raw_frac, 'frac_snapped': float(keep[valid].mean()) if valid.any() else 0.0,
             'median_abs_off': float(np.median(np.abs(sm[valid]))) if valid.any() else None,
             'p95_abs_off': float(np.percentile(np.abs(sm[valid]), 95)) if valid.any() else None}
    meta['snap'] = stats
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(json.dumps(stats))


def cmd_check(a):
    prof = np.asarray(np.load(a.profiles, mmap_mode='r'))
    off = nearest_run_centre(prof, a.max_off, a.thr)
    f = np.isfinite(off)
    on_centre = prof[a.max_off] > a.thr
    print(json.dumps({'frac_found': float(f.mean()), 'median_abs_off': float(np.median(np.abs(off[f]))) if f.any() else None,
                      'frac_centre_on_sheet': float(on_centre.mean()),
                      'mean_signed_off': float(np.mean(off[f])) if f.any() else None}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('snap'); s.add_argument('mesh'); s.add_argument('profiles'); s.add_argument('out')
    c = sub.add_parser('check'); c.add_argument('profiles')
    for q in (s, c):
        q.add_argument('--max-off', type=int, default=15); q.add_argument('--thr', type=float, default=127)
    s.add_argument('--jump', type=float, default=6.0); s.add_argument('--sigma', type=float, default=1.0)
    s.add_argument('--normal-sign', type=float, default=1.0)
    a = p.parse_args()
    {'snap': cmd_snap, 'check': cmd_check}[a.cmd](a)
