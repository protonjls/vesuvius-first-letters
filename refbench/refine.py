#!/usr/bin/env python3
"""refine.py <init tifxyz> <ct_url> <work_dir> <out tifxyz> --template T.npy [options]
Method track REF M1 (2026-11-26): CT-only iterative refinement of a tifxyz surface toward the papyrus sheet by
template matching of CT intensity profiles along the surface normals.

Per iteration (radius rho from --rhos, coarse to fine):
 1. densify the mesh to ~--step vox (bilinear, as the renderer sees it); unit normals n = d/dcol x d/drow;
 2. CT profiles along n at offsets -(W+smax)..(W+smax), 0.25 vox (trilinear);
 3. per dense point: shift s in [-smax, smax] maximising the normalised cross-correlation of template(o - s) with the
    profile over |o| <= W, and that NCC c (template = mean CT profile along a reference surface's normals: it fixes
    where in the sheet profile the surface sits);
 4. node offset = Gaussian-weighted (sigma rho/2 vox) robust mean of s with weights max(c - cmin, 0); points with
    |s - first-pass mean| > --reject are dropped in a second pass;
 5. offsets clipped to +-clip and applied along the node normals.
The CT box (init bbox +- margin) is fetched once into <work_dir>/ct_box.npy (+ ct_box.json) and reused.
Writes <out>/{x,y,z}.tif + meta.json (init meta + refine params) and <out>/refine_log.json (per-iteration stats).
"""
import argparse, json, os, shutil, sys, time
import numpy as np, tifffile
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctbox

TOFF = np.arange(-15, 15.0001, 0.25)   # template grid


def load(d):
    G = np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'xyz'], -1).astype(np.float64)
    return G, json.load(open(f'{d}/meta.json'))


def node_normals(G, valid=None):
    if valid is not None and not valid.all():   # fill invalid nodes with the nearest valid node (one-sided differences at borders)
        _, ind = ndimage.distance_transform_edt(~valid, return_indices=True)
        G = G[ind[0], ind[1]]
    dc = np.gradient(G, axis=1); dr = np.gradient(G, axis=0); n = np.cross(dc, dr)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)


def densify(G, f):
    H, W = G.shape[:2]; V = (G[..., 2] > 0).astype(np.float64)
    u = np.arange(0, H - 1 + 1e-9, 1.0 / f); v = np.arange(0, W - 1 + 1e-9, 1.0 / f)
    uu, vv = np.meshgrid(u, v, indexing='ij')
    D = np.stack([ndimage.map_coordinates(np.where(V > 0, G[..., k], 0.0), [uu, vv], order=1) for k in range(3)], -1)
    ok = ndimage.map_coordinates(V, [uu, vv], order=1) > 0.999
    n = node_normals(D); ok = ndimage.binary_erosion(ok, iterations=1, border_value=0) if ok.sum() > 0 else ok
    return D, n, ok


def get_box(G, url, work, margin):
    P = G[G[..., 2] > 0]; lo = np.floor(P.min(0) - margin).astype(int); hi = np.ceil(P.max(0) + margin).astype(int)
    lo = np.maximum(lo, 0)
    need = [int(lo[2]), int(hi[2]), int(lo[1]), int(hi[1]), int(lo[0]), int(hi[0])]
    import glob
    for jp in sorted(glob.glob(f'{work}/ct_box*.json')):          # any cached box that covers (never overwritten)
        have = json.load(open(jp))
        b = have['box']
        if have.get('url') == url and b[0] <= need[0] and b[1] >= need[1] and b[2] <= need[2] and b[3] >= need[3] and b[4] <= need[4] and b[5] >= need[5]:
            return np.load(jp[:-5] + '.npy', mmap_mode='r'), b
    tmp = os.environ.get('SLURM_TMPDIR', work) + '/ctchunks'
    info = ctbox.fetch(url, tmp, need)
    vol = ctbox.load(tmp, need)
    os.makedirs(work, exist_ok=True)
    stem = f'{work}/ct_box' if not os.path.exists(f'{work}/ct_box.json') else f'{work}/ct_box_' + '_'.join(map(str, need))
    np.save(stem + '.part.npy', vol); os.replace(stem + '.part.npy', stem + '.npy')
    json.dump(dict(url=url, box=need, fetch=info), open(stem + '.json', 'w'))
    shutil.rmtree(tmp, ignore_errors=True)
    return np.load(f'{work}/ct_box.npy', mmap_mode='r'), need


def ncc_shift(tmpl, prof, poff, W, smax, sstep=0.25):
    w = np.abs(poff) <= W + 1e-9
    p = prof[:, w].astype(np.float64); p -= p.mean(1, keepdims=True); pn = np.linalg.norm(p, axis=1) + 1e-9
    shifts = np.arange(-smax, smax + 1e-9, sstep)
    C = np.empty((len(p), len(shifts)), np.float32)
    for j, s in enumerate(shifts):
        t = np.interp(poff[w] - s, TOFF, tmpl); t = t - t.mean(); t /= np.linalg.norm(t) + 1e-9
        C[:, j] = (p @ t) / pn
    j = np.argmax(C, 1); best = C[np.arange(len(p)), j]
    # parabolic sub-step refinement at interior maxima
    jj = np.clip(j, 1, len(shifts) - 2); cm = C[np.arange(len(p)), jj - 1]; c0 = C[np.arange(len(p)), jj]; cp = C[np.arange(len(p)), jj + 1]
    den = cm - 2 * c0 + cp; d = np.where((j == jj) & (den < -1e-9), 0.5 * (cm - cp) / np.where(den < -1e-9, den, -1), 0.0)
    bs = shifts[j] + np.clip(d, -0.5, 0.5) * sstep
    return bs, best


def wgauss(val, w, sigma_px):
    num = ndimage.gaussian_filter(val * w, sigma_px, mode='constant'); den = ndimage.gaussian_filter(w, sigma_px, mode='constant')
    return num / np.maximum(den, 1e-6), den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('init'); ap.add_argument('ct_url'); ap.add_argument('work'); ap.add_argument('out')
    ap.add_argument('--template', required=True); ap.add_argument('--rhos', default='40,30,20,20')
    ap.add_argument('--W', type=float, default=9.0); ap.add_argument('--smax', type=float, default=4.0)
    ap.add_argument('--step', type=float, default=2.0); ap.add_argument('--cmin', type=float, default=0.3)
    ap.add_argument('--reject', type=float, default=2.5); ap.add_argument('--clip', type=float, default=4.0)
    ap.add_argument('--margin', type=float, default=40.0)
    ap.add_argument('--total-clip', type=float, default=6.0)
    a = ap.parse_args()
    t0 = time.time()
    G, meta = load(a.init); sc = float(meta.get('scale', [1.0])[0]); h = 1.0 / sc
    tmpl = np.load(a.template).astype(np.float64)
    vol, box = get_box(G, a.ct_url, a.work, a.margin)
    f = max(1, int(round(h / a.step)))
    poff = np.arange(-(a.W + a.smax), a.W + a.smax + 1e-9, 0.25)
    log = dict(args=vars(a), box=box, iters=[])
    valid = G[..., 2] > 0
    cum = np.zeros(G.shape[:2])
    for it, rho in enumerate(map(float, a.rhos.split(','))):
        D, Nd, ok = densify(G, f)
        idx = np.argwhere(ok); P = D[ok]; N = Nd[ok]
        prof = np.empty((len(P), len(poff)), np.float32)
        for i in range(0, len(P), 20000):
            pts = P[i:i + 20000, None, :] + poff[None, :, None] * N[i:i + 20000, None, :]
            prof[i:i + 20000] = ctbox.sample(vol, box, pts)
        good = np.all(np.isfinite(prof), 1)
        s, c = ncc_shift(tmpl, np.nan_to_num(prof), poff, a.W, a.smax)
        S = np.zeros(ok.shape); Wt = np.zeros(ok.shape)
        S[ok] = s; Wt[ok] = np.where(good, np.maximum(c - a.cmin, 0), 0)
        sig = (rho / 2.0) / (h / f)          # dense-grid pixels
        m1, _ = wgauss(S, Wt, sig)
        Wt2 = Wt * (np.abs(S - m1) <= a.reject)
        m2, den = wgauss(S, Wt2, sig)
        node = m2[::f, ::f][:G.shape[0], :G.shape[1]]
        dn = den[::f, ::f][:G.shape[0], :G.shape[1]]
        node = np.where(dn > 1e-3, node, 0.0)
        node = np.clip(node, -a.clip, a.clip)
        node = np.clip(cum + node, -a.total_clip, a.total_clip) - cum; cum += node
        nn = node_normals(G, valid)
        G = np.where(valid[..., None], G + node[..., None] * nn, G)
        st = dict(it=it, rho=rho, n=int(len(P)), ncc_med=float(np.median(c[good])) if good.any() else None,
                  shift_med=float(np.median(s[good])) if good.any() else None, node_abs_med=float(np.median(np.abs(node[valid]))),
                  node_p90=float(np.percentile(np.abs(node[valid]), 90)), cum_abs_med=float(np.median(np.abs(cum[valid]))), cum_p90=float(np.percentile(np.abs(cum[valid]), 90)), t=round(time.time() - t0, 1))
        log['iters'].append(st); print(json.dumps(st), flush=True)
    os.makedirs(a.out, exist_ok=True)
    Gw = np.where(valid[..., None], G, -1.0)
    for k, cn in enumerate('xyz'):
        tifffile.imwrite(f'{a.out}/{cn}.tif', Gw[..., k].astype(np.float32))
    P = G[valid]; meta = dict(meta); meta['bbox'] = [P.min(0).tolist(), P.max(0).tolist()]
    meta['refine'] = dict(tool='tools/ref/refine.py M1', init=a.init, rhos=a.rhos, W=a.W, smax=a.smax, step=a.step, cmin=a.cmin,
                          reject=a.reject, clip=a.clip, total_clip=a.total_clip, template=a.template)
    json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1)
    json.dump(log, open(f'{a.out}/refine_log.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
