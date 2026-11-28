#!/usr/bin/env python3
"""band_sheets.py <map_dir> <keep_list> <out_dir> [--order S] [--tile-mm 37.5] [--px 500] [--min-cover 0.15] [--per 12] [--cols 2]
                  [--seed 0] [--prefix B]
Blind review sheets pooled over a band (output of bandscreen/band_studio.sh).
Sources: <wNNN>_<order>.png of every winding in keep_list (kind 'map') and <wNNN>_<order>o+15.png where present (kind 'null').
Each source is cut into tiles --tile-mm wide x min(--tile-mm, source height) tall with half-tile overlap in both axes, kept when
>= --min-cover of the tile area is surface (> 0), area-downsampled to --px per --tile-mm (same mm/px for every tile), a 1-cm bar
drawn at the lower left. All tiles of all sources are shuffled together (seeded) and coded <prefix>0001..; --per tiles per sheet
in --cols columns. Writes <out_dir>/sheet_NNN.jpg and <out_dir>/key.tsv (code, source, kind, x0, y0, x1, y1 in source px,
sheet, slot); keep key.tsv away from blind reviewers. pixel_mm from <wNNN>.json.
"""
import argparse, json, os, random
import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('maps'); ap.add_argument('keep'); ap.add_argument('out')
    ap.add_argument('--order', default='S'); ap.add_argument('--tile-mm', type=float, default=37.5)
    ap.add_argument('--px', type=int, default=500); ap.add_argument('--min-cover', type=float, default=0.15)
    ap.add_argument('--per', type=int, default=12); ap.add_argument('--cols', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--prefix', default='B')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    keep = [l.strip() for l in open(a.keep) if l.strip()]
    srcs = []
    for w in keep:
        meta = os.path.join(a.maps, f'{w}.json')
        if not os.path.exists(meta):
            print('missing', w); continue
        pm = json.load(open(meta))['pixel_mm']
        for kind, suf in (('map', a.order), ('null', a.order + 'o+15')):
            p = os.path.join(a.maps, f'{w}_{suf}.png')
            if os.path.exists(p):
                srcs.append((f'{w}_{suf}', kind, p, pm))
    tiles = []
    for name, kind, p, pm in srcs:
        m = np.asarray(Image.open(p).convert('L')); H, W = m.shape
        sw = int(round(a.tile_mm / pm)); sh = min(sw, H); stx, sty = sw // 2, max(sh // 2, 1)
        ys = list(range(0, max(H - sty, 1), sty)) if H > sh else [0]
        for y in ys:
            for x in range(0, max(W - stx, 1), stx):
                t = m[y:y + sh, x:x + sw]
                if t.size and (t > 0).sum() / float(sw * sh) >= a.min_cover:
                    tiles.append((name, kind, p, pm, x, y, min(x + sw, W), min(y + sh, H), sw, sh))
    rng = random.Random(a.seed); rng.shuffle(tiles)
    lab = 22
    key = ['code\tsource\tkind\tx0\ty0\tx1\ty1\tsheet\tslot']
    cache = {}
    nsheet = 0
    for i0 in range(0, len(tiles), a.per):
        chunk = tiles[i0:i0 + a.per]; nsheet += 1
        hs = [int(round(c[9] * a.px / c[8])) for c in chunk]
        rows = (len(chunk) + a.cols - 1) // a.cols
        rh = [max(hs[r * a.cols:(r + 1) * a.cols]) for r in range(rows)]
        sheet = Image.new('L', (a.cols * (a.px + 10), sum(h + lab + 10 for h in rh)), 40)
        d = ImageDraw.Draw(sheet)
        for j, (name, kind, p, pm, x0, y0, x1, y1, sw, sh) in enumerate(chunk):
            if p not in cache:
                cache.clear(); cache[p] = np.asarray(Image.open(p).convert('L'))
            m = cache[p]
            code = f'{a.prefix}{i0 + j + 1:04d}'
            t = np.zeros((sh, sw), np.uint8); t[:y1 - y0, :x1 - x0] = m[y0:y1, x0:x1]
            im = Image.fromarray(t).resize((a.px, hs[j]), Image.BOX)
            bar = int(round(10.0 / pm * a.px / sw))
            dd = ImageDraw.Draw(im); dd.rectangle([8, hs[j] - 14, 8 + bar, hs[j] - 9], fill=255)
            r = j // a.cols
            cx, cy = (j % a.cols) * (a.px + 10) + 5, sum(h + lab + 10 for h in rh[:r]) + 5
            d.text((cx, cy), code, fill=255); sheet.paste(im, (cx, cy + lab))
            key.append(f'{code}\t{name}\t{kind}\t{x0}\t{y0}\t{x1}\t{y1}\t{nsheet}\t{j + 1}')
        sheet.save(os.path.join(a.out, f'sheet_{nsheet:03d}.jpg'), quality=92)
    open(os.path.join(a.out, 'key.tsv'), 'w').write('\n'.join(key) + '\n')
    nn = sum(1 for t in tiles if t[1] == 'null')
    print(f'{len(srcs)} sources, {len(tiles)} tiles ({nn} null), {a.tile_mm} mm wide at {a.px} px -> {nsheet} sheets in {a.out}')


if __name__ == '__main__':
    main()
