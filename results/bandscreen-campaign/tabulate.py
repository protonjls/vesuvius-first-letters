#!/usr/bin/env python3
"""tabulate.py: re-score every zero-hit band in zero_hit/ with bandscreen/screen_score.py and check bands.tsv.
For each band in bands.tsv with files 'zero_hit/<band>', runs the released scorer on key.tsv + grades_R1..3.tsv and checks
that the tile count, null count, null rule and 'no hits' match the table. Then prints totals over all bands.
Usage (from the repository root or anywhere): python3 results/bandscreen-campaign/tabulate.py   -> exit 0 if every check passes.
Needs only Python 3 (standard library)."""
import os, re, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__))
SCORER = os.path.join(H, '..', '..', 'bandscreen', 'screen_score.py')
rows = [l.rstrip('\n').split('\t') for l in open(os.path.join(H, 'bands.tsv'))]
hd, rows = rows[0], rows[1:]
ix = {k: i for i, k in enumerate(hd)}
bad = 0
for r in rows:
    if not r[ix['files']].startswith('zero_hit/'): continue
    d = os.path.join(H, r[ix['files']])
    out = subprocess.run([sys.executable, SCORER, f'{d}/key.tsv'] + [f'{d}/grades_R{j}.tsv' for j in (1, 2, 3)],
                         capture_output=True, text=True, check=True).stdout
    t, n = map(int, re.search(r'tiles (\d+) null (\d+)', out).groups())
    nr = re.search(r'null rule \([^)]*\) (\w+)', out).group(1)
    hits = out.split('HITS')[1].split(':', 1)[1].strip()
    cand = [int(x) for x in re.findall(r'R\d: graded \d+, candidate\+ (\d+)', out)]
    ok = (t - n == int(r[ix['map_tiles']]) and n == int(r[ix['null_tiles']]) and nr == r[ix['null_rule']] and hits == 'none')
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {r[0]:24s} map tiles {t - n:4d} null {n:3d} null rule {nr:5s} candidate+ per reviewer {cand} hits {hits}")
tot = lambda k, sel=lambda r: True: sum(int(r[ix[k]]) for r in rows if sel(r))
print(f"\n{len(rows)} bands on {len({r[1] for r in rows})} scrolls: {tot('map_tiles')} map tiles, {tot('null_tiles')} null tiles, "
      f"{tot('hit_tiles')} hit tiles ({100 * tot('hit_tiles') / tot('map_tiles'):.2f}%), "
      f"{sum(1 for r in rows if r[ix['hit_tiles']] == '0')} bands with no hit, {tot('places_confirmed')} places taken to controls")
for s in sorted({r[1] for r in rows}):
    sel = lambda r, s=s: r[1] == s
    print(f"  {s:11s} bands {sum(1 for r in rows if sel(r))}  map tiles {tot('map_tiles', sel):5d}  hit tiles {tot('hit_tiles', sel):2d}  "
          f"places {tot('places_confirmed', sel)}")
print('ALL OK' if not bad else f'{bad} BAD')
sys.exit(1 if bad else 0)
