#!/usr/bin/env python3
"""band_keep.py <snap_stats.jsonl> <out_prefix> [--max-off 4] [--min-found 0.5] [--part 20]
Keep list of a snapped band: keep a winding iff its re-render check has median |offset| <= --max-off voxels AND a sheet was
found at >= --min-found of its nodes (snap_band.sh writes both into snap_stats.jsonl). Writes <out_prefix>.txt (band order)
and parts <out_prefix>_A.txt, _B.txt ... of --part kept windings each (last part = remainder), for one GPU job per part.
Prints the counts and the windings at keep-list positions 25/50/75% (inputs for frame_sign.py)."""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument('stats'); ap.add_argument('out')
ap.add_argument('--max-off', type=float, default=4.0); ap.add_argument('--min-found', type=float, default=0.5)
ap.add_argument('--part', type=int, default=20)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.stats) if l.strip()]
keep = [r['winding'] for r in sorted(rows, key=lambda r: r['winding'])
        if r.get('check') and r['check'].get('median_abs_off') is not None
        and r['check']['median_abs_off'] <= a.max_off and r['check']['frac_found'] >= a.min_found]
open(a.out + '.txt', 'w').write('\n'.join(keep) + '\n')
for k in range(0, len(keep), a.part):
    open('%s_%s.txt' % (a.out, chr(65 + k // a.part)), 'w').write('\n'.join(keep[k:k + a.part]) + '\n')
n = len(keep)
print(json.dumps(dict(windings=len(rows), kept=n, parts=(n + a.part - 1) // a.part,
                      middle=[keep[int(n * f)] for f in (0.25, 0.5, 0.75)] if n else [])))
