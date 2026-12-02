#!/usr/bin/env python3
"""Synthetic tests of bandscreen/ (no network, no GPU): snap offset recovery, keep thresholds, frame sign on a synthetic
cylinder in both column directions, sheet tiling/coding/key, screening rules and the award-tile rule. Run: python3 tests/test_bandscreen.py"""
import json, os, subprocess, sys, tempfile
import numpy as np
import tifffile
from PIL import Image

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def run(*a):
    r = subprocess.run([PY, *a], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def write_mesh(d, x, y, z, scale=0.05):
    os.makedirs(d, exist_ok=True)
    for c, a in zip('xyz', (x, y, z)):
        tifffile.imwrite(f'{d}/{c}.tif', a.astype(np.float32))
    json.dump({'scale': [scale, scale], 'format': 'tifxyz'}, open(f'{d}/meta.json', 'w'))


def test_snap(t):
    # flat sheet z = 100 + 0*..., grid normal n = dcol x drow = (1,0,0) x (0,1,0) = (0,0,1); sheet found at offset +3
    R, C, M = 30, 40, 15
    yy, xx = np.mgrid[0:R, 0:C].astype(np.float32) * 20
    zz = np.full((R, C), 100.0, np.float32)
    write_mesh(f'{t}/m', xx, yy, zz)
    prof = np.zeros((2 * M + 1, R, C), np.uint8); prof[M + 2:M + 5] = 255          # run at offsets +2..+4, centre +3
    np.save(f'{t}/prof.npy', prof)
    s = json.loads(run(f'{H}/snap.py', 'snap', f'{t}/m', f'{t}/prof.npy', f'{t}/s', '--normal-sign', '1'))
    z2 = tifffile.imread(f'{t}/s/z.tif')
    assert abs(float(np.median(z2)) - 103.0) < 1e-3 and abs(s['median_abs_off'] - 3) < 1e-3, (np.median(z2), s)
    s = json.loads(run(f'{H}/snap.py', 'snap', f'{t}/m', f'{t}/prof.npy', f'{t}/s2', '--normal-sign', '-1'))
    assert abs(float(np.median(tifffile.imread(f'{t}/s2/z.tif'))) - 97.0) < 1e-3
    prof0 = np.zeros_like(prof); prof0[M - 1:M + 2] = 255
    np.save(f'{t}/prof0.npy', prof0)
    c = json.loads(run(f'{H}/snap.py', 'check', f'{t}/prof0.npy'))
    assert c['median_abs_off'] == 0 and c['frac_found'] == 1.0, c
    print('snap ok')


def test_keep(t):
    rows = [dict(winding='w%03d' % i, check=dict(median_abs_off=off, frac_found=f))
            for i, (off, f) in enumerate([(0.5, 0.9), (4.0, 0.5), (4.5, 0.9), (1.0, 0.4), (2.0, 0.8)])]
    open(f'{t}/st.jsonl', 'w').write('\n'.join(json.dumps(r) for r in rows) + '\n')
    o = json.loads(run(f'{H}/band_keep.py', f'{t}/st.jsonl', f'{t}/keep', '--part', '2'))
    assert open(f'{t}/keep.txt').read().split() == ['w000', 'w001', 'w004'], open(f'{t}/keep.txt').read()
    assert o['kept'] == 3 and o['parts'] == 2 and open(f'{t}/keep_B.txt').read().split() == ['w004']
    print('keep ok')


def test_frame(t):
    json.dump({'control_points': [dict(x=500, y=500, z=0, score=100), dict(x=500, y=500, z=1000, score=100)]},
              open(f'{t}/umb.json', 'w'))
    ang = np.linspace(0.2, 1.4, 60); zs = np.linspace(100, 400, 20)
    A, Z = np.meshgrid(ang, zs)
    x = 500 + 300 * np.cos(A); y = 500 + 300 * np.sin(A)
    write_mesh(f'{t}/ccw', x, y, Z); write_mesh(f'{t}/cw', x[:, ::-1], y[:, ::-1], Z)
    out = [json.loads(l) for l in run(f'{H}/frame_sign.py', f'{t}/umb.json', f'{t}/ccw', f'{t}/cw').splitlines()]
    assert out[0]['sign'] == 1 and out[1]['sign'] == -1 and out[0]['frac_pos'] > 0.99, out
    print('frame ok')


def test_sheets(t):
    os.makedirs(f'{t}/maps', exist_ok=True)
    rng = np.random.default_rng(0)
    for w, W in (('w001', 9000), ('w002', 5000)):
        Image.fromarray((rng.random((1500, W)) * 255).astype(np.uint8)).save(f'{t}/maps/{w}_S.png')
        json.dump({'pixel_mm': 0.009362}, open(f'{t}/maps/{w}.json', 'w'))
    Image.fromarray((rng.random((1500, 9000)) * 255).astype(np.uint8)).save(f'{t}/maps/w001_So+15.png')
    open(f'{t}/keep.txt', 'w').write('w001\nw002\nw003\n')                              # w003 has no map: skipped
    o = run(f'{H}/band_sheets.py', f'{t}/maps', f'{t}/keep.txt', f'{t}/sh', '--seed', '3', '--prefix', 'T')
    key = [l.rstrip('\n').split('\t') for l in open(f'{t}/sh/key.tsv')][1:]
    sw = int(round(37.5 / 0.009362))                                                    # 4006 px tiles, half overlap
    n1 = len(range(0, 9000 - sw // 2, sw // 2)); n2 = len(range(0, 5000 - sw // 2, sw // 2))
    assert len(key) == 2 * n1 + n2, (len(key), n1, n2, o)
    assert sum(k[2] == 'null' for k in key) == n1 and len({k[0] for k in key}) == len(key)
    assert all(k[1] in ('w001_S', 'w001_So+15', 'w002_S') for k in key)
    nsh = (len(key) + 11) // 12
    assert sorted(f for f in os.listdir(f'{t}/sh') if f.endswith('.jpg')) == ['sheet_%03d.jpg' % i for i in range(1, nsh + 1)]
    print('sheets ok')


def test_score(t):
    key = ['code\tsource\tkind\tx0\ty0\tx1\ty1\tsheet\tslot'] + [f'K{i:02d}\tw00{i % 3}_S\tmap\t0\t0\t10\t10\t1\t{i}' for i in range(10)]
    key += [f'N{i}\tw000_So+15\tnull\t0\t0\t10\t10\t2\t{i}' for i in range(3)]
    open(f'{t}/key.tsv', 'w').write('\n'.join(key) + '\n')
    g = {1: 'K01\tcandidate\tx\ty\nK02\tstrong\tx\ty\nN0\tweak\tx\ty\n', 2: 'K01\tcandidate\tx\ty\nK03\tcandidate\tx\ty\n',
         3: 'K02\tcandidate\tx\ty\nN1\tcandidate\tx\ty\nN2\tcandidate\tx\ty\n'}
    for j, s in g.items():
        open(f'{t}/g{j}.tsv', 'w').write('code\tgrade\twhere\tnotes\n' + s + '# sheets viewed: 2\n')
    o = run(f'{H}/screen_score.py', f'{t}/key.tsv', f'{t}/g1.tsv', f'{t}/g2.tsv', f'{t}/g3.tsv', '--positive', 'K03')
    hits = [l for l in o.splitlines() if l.startswith('HITS')][0]
    assert hits.startswith('HITS (map tiles candidate+ by >= 2 of 3): K01') and 'K02' in hits and 'K03' not in hits, o
    assert 'null rule (<= 1 per reviewer, 3 nulls) False' in o and 'positive K03 w000_S x0-10: candidate+ by 1 of 3' in o, o
    print('score ok')


def test_award(t):
    # two flat windings 40 voxels apart (w000 at z 100, w001 at z 140), 20-voxel grid (scale 0.05 -> 1 px per voxel);
    # reference = a patch of nodes 1 voxel above w000 at x 400-800, y 100-300
    R, C = 30, 60
    yy, xx = np.mgrid[0:R, 0:C].astype(np.float32) * 20
    for w, z in (('w000', 100.0), ('w001', 140.0)):
        write_mesh(f'{t}/band/{w}', xx, yy, np.full((R, C), z, np.float32))
    ry, rx = np.mgrid[0:11, 0:21].astype(np.float32) * 20
    write_mesh(f'{t}/ref', rx + 400, ry + 100, np.full(rx.shape, 101.0, np.float32))
    open(f'{t}/keep.txt', 'w').write('w000\nw001\n')
    key = ['code\tsource\tkind\tx0\ty0\tx1\ty1\tsheet\tslot', 'A1\tw000_S\tmap\t0\t0\t1000\t500\t1\t1',
           'A2\tw000_S\tmap\t700\t0\t1100\t500\t1\t2', 'A3\tw000_S\tmap\t0\t400\t1000\t580\t1\t3',
           'A4\tw001_S\tmap\t0\t0\t1000\t500\t1\t4', 'A5\tw000_So+15\tnull\t0\t0\t1000\t500\t2\t1']
    open(f'{t}/key.tsv', 'w').write('\n'.join(key) + '\n')
    o = json.loads(run(f'{H}/award_tiles.py', f'{t}/ref', '0:11', '0:21', f'{t}/band', f'{t}/keep.txt', f'{t}/key.tsv'))
    # A1 holds the whole award x-extent; A2 < half of it; A3 misses its y-extent; A4 is the wrong winding; A5 is a null
    assert o['valid'] and list(o['award_windings']) == ['w000'] and o['codes'] == 'A1', o
    b = o['award_windings']['w000']
    assert abs(b['px_x'][0] - 400) <= 20 and abs(b['px_x'][1] - 800) <= 20 and o['top_share']['w001']['share'] == 0, o
    # reference midway between the windings (20 voxels from each, beyond --max-d 15): the fit does not follow it
    write_mesh(f'{t}/ref2', rx + 400, ry + 100, np.full(rx.shape, 120.0, np.float32))
    o = json.loads(run(f'{H}/award_tiles.py', f'{t}/ref2', '0:11', '0:21', f'{t}/band', f'{t}/keep.txt', f'{t}/key.tsv'))
    assert not o['valid'] and o['codes'] == '' and o['award_tiles'] == [], o
    print('award ok')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as t:
        for f in (test_snap, test_keep, test_frame, test_sheets, test_score, test_award):
            os.makedirs(f'{t}/{f.__name__}'); f(f'{t}/{f.__name__}')
    print('all tests passed')
