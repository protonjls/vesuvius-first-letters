#!/usr/bin/env python3
"""screen_score.py <key.tsv> <grades_R1.tsv> <grades_R2.tsv> <grades_R3.tsv> [--positive CODE,CODE,...]
Scores a blind band review (3 reviewers grading the tiles of band_sheets.py; grades.tsv format in brief_template.md).
- per reviewer: tiles graded candidate+ (candidate or strong), null tiles candidate+, null tiles weak+;
- null rule: null tiles candidate+ <= 5% of null tiles per reviewer (<= 1 if fewer than 20 null tiles);
- HITS = map tiles candidate+ by >= 2 of 3 reviewers (-> follow-up controls);
- --positive: measured-positive tiles (descriptive sensitivity check): how many reviewers grade each candidate+.
Prints the table; exit 0.
"""
import sys

GR = {'none': 0, 'weak': 1, 'candidate': 2, 'strong': 3}


def main():
    a = sys.argv[1:]
    pos = []
    if '--positive' in a:
        i = a.index('--positive'); pos = [c for c in a[i + 1].split(',') if c]; a = a[:i] + a[i + 2:]
    key = {}
    for l in open(a[0]):
        r = l.rstrip('\n').split('\t')
        if r[0] == 'code': continue
        key[r[0]] = dict(source=r[1], kind=r[2], x0=int(r[3]), y0=int(r[4]), x1=int(r[5]), y1=int(r[6]))
    nulls = [c for c, k in key.items() if k['kind'] == 'null']
    lim = 1 if len(nulls) < 20 else int(0.05 * len(nulls))
    print(f'tiles {len(key)} null {len(nulls)} null limit per reviewer {lim} positive {pos}')
    cand = {}
    null_ok = True
    for j, g in enumerate(a[1:], 1):
        gd = {}
        for l in open(g):
            if l.startswith('#') or l.startswith('code'): continue
            r = l.rstrip('\n').split('\t')
            if len(r) < 2 or r[0] not in key: continue
            gd[r[0]] = max(gd.get(r[0], 0), GR.get(r[1].strip().lower(), 0))
        cp = sorted(c for c, v in gd.items() if v >= 2)
        nc = [c for c in cp if key[c]['kind'] == 'null']; nw = sorted(c for c, v in gd.items() if v >= 1 and key[c]['kind'] == 'null')
        null_ok &= len(nc) <= lim
        print(f'R{j}: graded {len(gd)}, candidate+ {len(cp)}: ' + ', '.join(f'{c}={key[c]["source"]}' for c in cp))
        print(f'R{j}: null tiles candidate+ {len(nc)} {nc}; null tiles graded weak+ {nw}')
        for c in cp: cand.setdefault(c, []).append(j)
    hits = sorted(c for c, v in cand.items() if len(v) >= 2 and key[c]['kind'] == 'map')
    print(f'null rule (<= {lim} per reviewer, {len(nulls)} nulls) {null_ok}')
    print('HITS (map tiles candidate+ by >= 2 of 3): ' + (', '.join(
        f'{c} {key[c]["source"]} x{key[c]["x0"]}-{key[c]["x1"]} y{key[c]["y0"]}-{key[c]["y1"]} ({len(cand[c])})' for c in hits) or 'none'))
    for c in pos:
        print(f'positive {c} {key[c]["source"]} x{key[c]["x0"]}-{key[c]["x1"]}: candidate+ by {len(cand.get(c, []))} of 3')


if __name__ == '__main__':
    main()
