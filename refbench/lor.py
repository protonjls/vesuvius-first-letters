#!/usr/bin/env python3
"""lor.py -- method track REF candidate M4 (2026-11-26): learned offset regressor, CT only.

A small fully-convolutional 3D->2D CNN reads CT sampled along a surface's normals (depth -12..12 vox, 1-vox steps, on the
surface's 1-vox dense grid) and predicts, per surface pixel, the offset along the normal to the reference (hand-refined)
surface. Training pairs come from the reference itself: the sampling surface is the reference displaced by a random smooth
field delta (constant + tilt + bump), the target is -delta. No ink-model output is used anywhere.

  train : lor.py train <ref tifxyz> <work dir (CT box cache)> <out dir> [--steps 4000] [--seed 0]
          train region = reference nodes outside --exclude boxes (rows r0:r1 cols c0:c1, node units);
          validation = synthetic pairs inside --val box (excluded from training).
  refine: lor.py refine <model dir> <work dir> <init tifxyz> <out tifxyz> [--iters 3] [--sigma 6] [--up 2]
          upsample the init mesh by --up (node spacing / up), then per iteration: sample, predict, Gaussian-smooth the offset
          map (sigma vox, masked), move nodes along their normals (clip +-4 per iteration).
CT box: refine.get_box (fetched once from --url into <work>/ct_box.npy, reused when it covers the mesh + margin).
Normalisation: (CT - mean) / std with mean/std over the region's sampled CT (train: training region; refine: init region).
"""
import argparse, json, os, sys, time
import numpy as np, tifffile, torch, torch.nn as nn
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from surf_dist import load, densify, normals
from refine import get_box, node_normals

DEPTH = np.arange(-12, 12.0001, 1.0, dtype=np.float32)
URL = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0'


class Sampler:
    """trilinear sampling of a uint8 CT box held on the GPU (flattened; corners via torch.take)."""
    def __init__(s, vol, box, dev):
        s.v = torch.from_numpy(np.array(vol)).to(dev).reshape(-1); s.shape = vol.shape
        s.o = torch.tensor([box[4], box[2], box[0]], dtype=torch.float32, device=dev)   # xyz origin
        s.dev = dev

    def __call__(s, X):           # X (..., 3) xyz float32 tensor -> (...) float32, 0 outside
        Z, Y, Xn = s.shape
        p = X - s.o; x, y, z = p[..., 0], p[..., 1], p[..., 2]
        ok = (x >= 0) & (y >= 0) & (z >= 0) & (x <= Xn - 1.001) & (y <= Y - 1.001) & (z <= Z - 1.001)
        x = x.clamp(0, Xn - 1.001); y = y.clamp(0, Y - 1.001); z = z.clamp(0, Z - 1.001)
        x0 = x.floor(); y0 = y.floor(); z0 = z.floor(); fx = x - x0; fy = y - y0; fz = z - z0
        x0 = x0.long(); y0 = y0.long(); z0 = z0.long()
        base = (z0 * Y + y0) * Xn + x0
        out = 0
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    w = (fz if dz else 1 - fz) * (fy if dy else 1 - fy) * (fx if dx else 1 - fx)
                    out = out + w * torch.take(s.v, base + (dz * Y + dy) * Xn + dx).float()
        return torch.where(ok, out, torch.zeros_like(out))


class Net(nn.Module):
    def __init__(s, c=24):
        super().__init__()
        b3 = lambda i, o: nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(inplace=True))
        b2 = lambda i, o, d=1: nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        pool = lambda: nn.MaxPool3d((2, 1, 1), ceil_mode=True)
        s.enc = nn.Sequential(b3(1, c), b3(c, c), pool(), b3(c, 2 * c), b3(2 * c, 2 * c), pool(), b3(2 * c, 2 * c), b3(2 * c, 2 * c), pool())
        s.head = nn.Sequential(b2(2 * c * 4, 64), b2(64, 64, 2), b2(64, 64, 4), b2(64, 64, 8), nn.Conv2d(64, 1, 1))

    def forward(s, x):            # x (B, 1, 25, H, W)
        x = s.enc(x); B, C, D, H, W = x.shape
        return s.head(x.reshape(B, C * D, H, W))[:, 0]


def dense_ref(ref):
    R, rs = load(ref); f = int(round(1 / rs))
    D, ok = densify(R, f); N = normals(D); ok = ndimage.binary_erosion(ok)
    return R, rs, f, D.astype(np.float32), N.astype(np.float32), ok


def box_mask(shape, f, boxes):
    m = np.zeros(shape, bool)
    for r0, r1, c0, c1 in boxes:
        m[r0 * f:r1 * f + 1, c0 * f:c1 * f + 1] = True
    return m


def parse_boxes(s):
    return [tuple(int(v) for v in b.replace(':', ',').split(',')) for b in s.split(';') if b]


def corners(mask, P):
    """top-left corners of P x P windows fully inside mask (summed-area table)."""
    S = np.pad(mask.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    tot = S[P:, P:] - S[:-P, P:] - S[P:, :-P] + S[:-P, :-P]
    return np.argwhere(tot == P * P)


def make_batch(rng, cor, D, N, samp, B, P, norm, dev, gen):
    sel = cor[rng.integers(0, len(cor), B)]
    ii = torch.as_tensor(sel[:, 0], device=dev)[:, None, None] + torch.arange(P, device=dev)[None, :, None]
    jj = torch.as_tensor(sel[:, 1], device=dev)[:, None, None] + torch.arange(P, device=dev)[None, None, :]
    Dp = D[ii, jj]; Np = N[ii, jj]                                     # (B, P, P, 3)
    if rng.random() < 0.5: Dp = Dp.flip(1); Np = Np.flip(1)
    if rng.random() < 0.5: Dp = Dp.flip(2); Np = Np.flip(2)
    u = torch.linspace(-1, 1, P, device=dev)
    U, V = torch.meshgrid(u, u, indexing='ij')
    r = lambda lo, hi: (torch.rand(B, 1, 1, device=dev, generator=gen) * (hi - lo) + lo)
    a = r(-4, 4); bu = r(-1.2, 1.2); bv = r(-1.2, 1.2); amp = r(-1.5, 1.5); sg = r(0.15, 0.6); cu = r(-0.7, 0.7); cv = r(-0.7, 0.7)
    delta = a + bu * U + bv * V + amp * torch.exp(-((U - cu) ** 2 + (V - cv) ** 2) / (2 * sg ** 2))
    delta = delta.clamp(-6, 6)
    dep = torch.as_tensor(DEPTH, device=dev)
    X = Dp[:, :, :, None, :] + (delta[..., None, None] + dep[None, None, None, :, None]) * Np[:, :, :, None, :]
    ct = samp(X)                                                        # (B, P, P, 25)
    x = ((ct - norm[0]) / norm[1]).permute(0, 3, 1, 2)[:, None]          # (B, 1, 25, P, P)
    return x, -delta


def train(a):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    R, rs, f, D, N, ok = dense_ref(a.ref)
    vol, box = get_box(R, a.url, a.work, 32.0)
    z0, z1, y0, y1, x0, x1 = box; lo = np.array([x0, y0, z0]) + 20; hi = np.array([x1, y1, z1]) - 21
    ok &= np.all((D >= lo) & (D <= hi), -1)
    excl = box_mask(ok.shape, f, parse_boxes(a.exclude)); valb = box_mask(ok.shape, f, parse_boxes(a.val))
    trm = ok & ~excl & ~valb; vam = ok & valb & ~excl
    P = a.patch; ct_tr = corners(trm, P); ct_va = corners(vam, P)
    print(json.dumps(dict(dense=list(ok.shape), train_px=int(trm.sum()), val_px=int(vam.sum()), train_windows=len(ct_tr), val_windows=len(ct_va), device=dev)), flush=True)
    samp = Sampler(vol, box, dev); Dt = torch.as_tensor(D, device=dev); Nt = torch.as_tensor(N, device=dev)
    # normalisation stats over the training region (depth samples along the reference normals)
    idx = np.argwhere(trm); idx = idx[rng.integers(0, len(idx), 200000)]
    Xs = Dt[idx[:, 0], idx[:, 1]][:, None, :] + torch.as_tensor(DEPTH, device=dev)[None, :, None] * Nt[idx[:, 0], idx[:, 1]][:, None, :]
    v = samp(Xs); norm = (float(v.mean()), float(v.std())); mprof = v.mean(0).cpu().numpy().tolist()
    net = Net(a.width).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    m = a.margin; vrng = np.random.default_rng(12345); vgen = torch.Generator(device=dev); vgen.manual_seed(12345)
    with torch.no_grad():
        vb = [make_batch(vrng, ct_va, Dt, Nt, samp, a.batch, P, norm, dev, vgen) for _ in range(8)]
    log = []; t0 = time.time()
    for st in range(a.steps):
        net.train(); x, y = make_batch(rng, ct_tr, Dt, Nt, samp, a.batch, P, norm, dev, gen)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
            p = net(x)
        loss = (p.float() - y)[:, m:-m, m:-m].abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if st % 250 == 0 or st == a.steps - 1:
            net.eval(); errs = []
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
                for x_, y_ in vb:
                    errs.append((net(x_).float() - y_)[:, m:-m, m:-m].abs().flatten())
            e = torch.cat(errs)
            rec = dict(step=st, loss=round(float(loss), 4), val_med=round(float(e.median()), 4), val_p90=round(float(e.quantile(0.9)), 4) if e.numel() < 16e6 else None, t=round(time.time() - t0, 1))
            log.append(rec); print(json.dumps(rec), flush=True)
    os.makedirs(a.out, exist_ok=True)
    torch.save(net.state_dict(), f'{a.out}/model.pt')
    json.dump(dict(args=vars(a), norm=norm, mean_profile=mprof, box=box, log=log, train_px=int(trm.sum()), val_px=int(vam.sum())), open(f'{a.out}/train.json', 'w'), indent=1)


def upsample(G, up):
    if up == 1:
        return G
    H, W = G.shape[:2]; V = (G[..., 2] > 0).astype(np.float64)
    u = np.arange(0, H - 1 + 1e-9, 1.0 / up); v = np.arange(0, W - 1 + 1e-9, 1.0 / up)
    uu, vv = np.meshgrid(u, v, indexing='ij')
    out = np.stack([ndimage.map_coordinates(np.where(V > 0, G[..., k], 0.0), [uu, vv], order=1) for k in range(3)], -1)
    okm = ndimage.map_coordinates(V, [uu, vv], order=1) > 0.999
    return np.where(okm[..., None], out, -1.0)


def predict_map(net, samp, D, N, ok, norm, dev, tile=256, pad=24):
    H, W = ok.shape; O = np.zeros((H, W), np.float32); dep = torch.as_tensor(DEPTH, device=dev)
    Dt = torch.as_tensor(D.astype(np.float32), device=dev); Nt = torch.as_tensor(N.astype(np.float32), device=dev)
    for i in range(0, H, tile):
        for j in range(0, W, tile):
            a0, a1 = max(i - pad, 0), min(i + tile + pad, H); b0, b1 = max(j - pad, 0), min(j + tile + pad, W)
            X = Dt[a0:a1, b0:b1, None, :] + dep[None, None, :, None] * Nt[a0:a1, b0:b1, None, :]
            x = ((samp(X) - norm[0]) / norm[1]).permute(2, 0, 1)[None, None]
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
                p = net(x).float()[0].cpu().numpy()
            O[i:min(i + tile, H), j:min(j + tile, W)] = p[i - a0:i - a0 + min(tile, H - i), j - b0:j - b0 + min(tile, W - j)]
    return np.where(ok, O, 0.0)


def refine(a):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tj = json.load(open(f'{a.model}/train.json')); norm = tj['norm']
    net = Net(tj['args']['width']).to(dev); net.load_state_dict(torch.load(f'{a.model}/model.pt', map_location=dev, weights_only=True)); net.eval()
    G, meta = np.stack([tifffile.imread(f'{a.init}/{c}.tif') for c in 'xyz'], -1).astype(np.float64), json.load(open(f'{a.init}/meta.json'))
    sc = float(meta.get('scale', [1.0])[0]) * a.up; G = upsample(G, a.up); valid = G[..., 2] > 0
    f = int(round(1 / sc))
    vol, box = get_box(G, a.url, a.work, a.margin); samp = Sampler(vol, box, dev)
    z0, z1, y0, y1, x0, x1 = box; lo = np.array([x0, y0, z0]) + 14; hi = np.array([x1, y1, z1]) - 15
    log = []; sgn = 1.0; t0 = time.time(); cum = np.zeros(G.shape[:2])
    for it in range(a.iters):
        D, okd = densify(np.where(valid[..., None], G, -1.0), f); N = normals(D); okd = ndimage.binary_erosion(okd)
        okd &= np.all((D >= lo) & (D <= hi), -1)
        if it == 0 and a.norm_region:    # re-estimate normalisation on this surface's region (other scans)
            idx = np.argwhere(okd); idx = idx[np.random.default_rng(0).integers(0, len(idx), min(200000, len(idx)))]
            X = torch.as_tensor((D[idx[:, 0], idx[:, 1]][:, None, :] + DEPTH[None, :, None] * N[idx[:, 0], idx[:, 1]][:, None, :]).astype(np.float32), device=dev)
            v = samp(X); norm = (float(v.mean()), float(v.std()))
        if it == 0:   # normal orientation check: mean profile vs the training mean profile and its reverse
            idx = np.argwhere(okd); idx = idx[np.random.default_rng(1).integers(0, len(idx), min(100000, len(idx)))]
            X = torch.as_tensor((D[idx[:, 0], idx[:, 1]][:, None, :] + DEPTH[None, :, None] * N[idx[:, 0], idx[:, 1]][:, None, :]).astype(np.float32), device=dev)
            mp = samp(X).mean(0).cpu().numpy(); tp = np.array(tj['mean_profile'])
            r_f = float(np.corrcoef(mp, tp)[0, 1]); r_r = float(np.corrcoef(mp[::-1], tp)[0, 1])
            if a.flip == 'auto':
                sgn = -1.0 if r_r > r_f else 1.0
            else:
                sgn = -1.0 if a.flip == 'yes' else 1.0
            log.append(dict(orient_r_fwd=r_f, orient_r_rev=r_r, sign=sgn)); print(json.dumps(log[-1]), flush=True)
        O = predict_map(net, samp, D, sgn * N, okd, norm, dev)
        w = okd.astype(np.float32)
        Os = ndimage.gaussian_filter(O * w, a.sigma) / np.maximum(ndimage.gaussian_filter(w, a.sigma), 1e-6) if a.sigma > 0 else O
        node = Os[::f, ::f][:G.shape[0], :G.shape[1]]; nw = ndimage.gaussian_filter(w, max(a.sigma, 1))[::f, ::f][:G.shape[0], :G.shape[1]]
        node = np.where(nw > 0.05, np.clip(node, -a.clip, a.clip), 0.0)
        nn_ = sgn * node_normals(G, valid); G = np.where(valid[..., None], G + node[..., None] * nn_, G); cum += node
        st = dict(it=it, pred_med=float(np.median(O[okd])), node_abs_med=float(np.median(np.abs(node[valid]))), node_p90=float(np.percentile(np.abs(node[valid]), 90)),
                  cum_abs_med=float(np.median(np.abs(cum[valid]))), t=round(time.time() - t0, 1))
        log.append(st); print(json.dumps(st), flush=True)
    os.makedirs(a.out, exist_ok=True)
    Gw = np.where(valid[..., None], G, -1.0)
    for k, cn in enumerate('xyz'):
        tifffile.imwrite(f'{a.out}/{cn}.tif', Gw[..., k].astype(np.float32))
    P = G[valid]; meta = dict(meta); meta['scale'] = [sc, sc]; meta['bbox'] = [P.min(0).tolist(), P.max(0).tolist()]
    meta['refine'] = dict(tool='tools/ref/lor.py M4', model=a.model, init=a.init, iters=a.iters, sigma=a.sigma, up=a.up, clip=a.clip, norm=norm, sign=sgn)
    json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1); json.dump(log, open(f'{a.out}/refine_log.json', 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    t = sp.add_parser('train'); t.add_argument('ref'); t.add_argument('work'); t.add_argument('out')
    t.add_argument('--steps', type=int, default=4000); t.add_argument('--batch', type=int, default=24); t.add_argument('--patch', type=int, default=48)
    t.add_argument('--margin', type=int, default=8); t.add_argument('--lr', type=float, default=2e-3); t.add_argument('--width', type=int, default=24)
    t.add_argument('--seed', type=int, default=0); t.add_argument('--url', default=URL)
    t.add_argument('--exclude', default='30:66,91:186'); t.add_argument('--val', default='30:66,0:91')
    r = sp.add_parser('refine'); r.add_argument('model'); r.add_argument('work'); r.add_argument('init'); r.add_argument('out')
    r.add_argument('--iters', type=int, default=3); r.add_argument('--sigma', type=float, default=6.0); r.add_argument('--up', type=int, default=2)
    r.add_argument('--clip', type=float, default=4.0); r.add_argument('--margin', type=float, default=16.0); r.add_argument('--url', default=URL); r.add_argument('--norm-region', action='store_true'); r.add_argument('--flip', default='auto', choices=['auto', 'yes', 'no'])
    a = ap.parse_args()
    train(a) if a.cmd == 'train' else refine(a)


if __name__ == '__main__':
    main()
