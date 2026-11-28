#!/usr/bin/env python3
"""Run the PHerc0211 winner's Studio soft-loss ink model (priyankaranke/vesuvius-studio-multiscroll-cpt @235e3be,
studio-multiscroll-cpt-20261023/hf/{inference,model}.py, used unchanged) on a VC3D render with an odd number of layers.

  studio_infer.py --sv render.zarr|.npy --hf DIR --ckpt model.safetensors --out PREFIX [--variants S,R,...]
                  [--batch 8] [--device cuda] [--amp bf16]

Studio's documented input: a 31-plane VC render (planes 00-30, plane 15 on the surface), stacked 23 down to 8, i.e.
surface offsets +8 .. -7 in that order. With N layers and centre c = (N-1)/2 the variants are
  X     : the input is already the 16 model-order planes (published Studio model input arrays)
  S<s>  : offsets +8+s .. -7+s (documented order, window shifted s voxels along the render normal)
  R<s>  : offsets -8+s .. +7+s (mirror order: for a mesh whose normal points the other way)
  So+15/So-15, Ro+15/Ro-15 : the same windows 15 voxels off the sheet (s = +-15)
  Sshuf, Rshuf : the d0 planes in a fixed random depth permutation (seed 0)
Names: S, R = s 0; Sd+1 etc. Writes PREFIX_<variant>.png (uint8 = round(255 p)) and PREFIX_ct.png (mean of offsets -2..+1).
"""
import argparse
import hashlib
import json
import struct
import sys
import time
import types

import numpy as np

SHA = '96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90'


def st_load(path, device='cpu'):
    """Minimal safetensors reader (used only if the safetensors package is absent)."""
    import torch
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    mm = np.memmap(path, dtype=np.uint8, mode='r')
    base = 8 + n
    out = {}
    for k, v in hdr.items():
        if k == '__metadata__':
            continue
        s, e = v['data_offsets']
        buf = np.array(mm[base + s:base + e])
        dt = v['dtype']
        if dt == 'BF16':
            t = torch.from_numpy(buf.view(np.int16)).view(torch.bfloat16)
        else:
            t = torch.from_numpy(buf.view({'F32': np.float32, 'F16': np.float16, 'I64': np.int64,
                                           'I32': np.int32}[dt]))
        out[k] = t.reshape(v['shape']).clone()
    return out


def load_sv(path):
    if path.endswith('.npy'):
        return np.load(path)
    import zarr
    g = zarr.open(path, mode='r')
    a = g['0'] if hasattr(g, 'keys') and '0' in g else g
    return np.asarray(a[:])


def window(v, name):
    if name == 'X':  # input already holds Studio's 16 planes in model order (e.g. a published model_input_planes16 array)
        assert v.shape[0] == 16, 'X needs a 16-plane model-order input'
        return np.ascontiguousarray(v), list(range(16))
    N = v.shape[0]
    c = (N - 1) // 2
    assert N % 2 == 1, 'odd layer count needed'
    order, rest = name[0], name[1:]
    shuf = rest == 'shuf'
    s = 0 if rest in ('', 'shuf') else int(rest[1:]) if rest[0] in 'do' else None
    offs = list(range(8, -8, -1)) if order == 'S' else list(range(-8, 8))
    idx = [c + o + s for o in offs]
    if min(idx) < 0 or max(idx) >= N:
        return None, idx
    x = v[idx]
    if shuf:
        x = x[np.random.default_rng(0).permutation(16)]
    return np.ascontiguousarray(x), idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sv', required=True)
    ap.add_argument('--hf', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--variants', default='S,R')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--amp', default='bf16')
    ap.add_argument('--save-npy', default='')
    ap.add_argument('--stride', type=int, default=64)
    ap.add_argument('--blend', default='hann')
    a = ap.parse_args()
    h = hashlib.sha256()
    with open(a.ckpt, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    assert h.hexdigest() == SHA, 'checkpoint sha256 mismatch ' + h.hexdigest()
    try:
        import safetensors.torch  # noqa: F401
        print('safetensors package present', flush=True)
    except ImportError:
        m = types.ModuleType('safetensors')
        mt = types.ModuleType('safetensors.torch')
        mt.load_file = st_load
        m.torch = mt
        sys.modules['safetensors'] = m
        sys.modules['safetensors.torch'] = mt
        print('safetensors absent: using st_load', flush=True)
    sys.path.insert(0, a.hf)
    import inference  # their file, unchanged
    import torch
    from PIL import Image
    v = load_sv(a.sv)
    print('render', v.shape, v.dtype, flush=True)
    if a.save_npy:
        np.save(a.save_npy, v)
    c = (v.shape[0] - 1) // 2
    ct = v[c - 2:c + 2].astype(np.float32).mean(0)
    Image.fromarray(np.clip(np.rint(ct), 0, 255).astype(np.uint8)).save(a.out + '_ct.png')
    model = inference.load_model(a.ckpt, a.device)
    print('model loaded; depth_logits softmax', np.round(model.depth_logits.softmax(0).detach().float().cpu().numpy(), 3).tolist(),
          flush=True)
    rep = {}
    for name in a.variants.split(','):
        x, idx = window(v, name)
        if x is None:
            print(name, 'skipped: layers', idx, flush=True)
            continue
        t0 = time.time()
        tmp = a.out + '_' + name + '.tmp.npy'
        p = inference.predict(model, x, tmp, a.device, a.batch, a.amp, a.stride, a.blend)
        p = np.array(p)
        import os
        os.remove(tmp)
        Image.fromarray(np.clip(np.rint(p * 255), 0, 255).astype(np.uint8)).save(a.out + '_' + name + '.png')
        valid = (x > 0).any(0)
        rep[name] = dict(stride=a.stride, blend=a.blend, layers=idx, seconds=round(time.time() - t0, 1), mean=float(p[valid].mean()),
                         p99=float(np.percentile(p[valid], 99)), frac_gt05=float((p[valid] > 0.5).mean()))
        print(name, json.dumps(rep[name]), flush=True)
    with open(a.out + '_report.json', 'w') as f:
        json.dump(rep, f, indent=1)


if __name__ == '__main__':
    main()
