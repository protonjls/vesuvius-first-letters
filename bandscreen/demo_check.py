#!/usr/bin/env python3
"""demo_check.py <demo_out_dir> <ref_png> <stageS_score.txt> -- checks of demo_0211.sh (README 'Known answer').
(c1) the demo's w034 Studio map reproduces the published run's map over the award row's extent in w034 (iso px x 2560-4240,
     y 340-980; results/bandscreen-0211/stageS/award_locate.json): Pearson r after Gaussian blur sigma 4 px over pixels > 0 in
     both (eroded 8 px), at shift 0 and best over shifts of -8..8 px; PASS iff best r >= 0.95.
(c2) the demo's sheet key holds a w034 tile whose box covers >= 50% of the award row's x extent.
(d)  screen_score.py on the shipped review (stageS/) reproduces: award tiles B0042 2 of 3 and B0291 3 of 3 reviewers, null rule met.
Writes <demo_out_dir>/demo_check.json and prints it; exit 0 iff all PASS."""
import json, sys
import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
out, refp, scorep = sys.argv[1:4]
AX0, AX1, AY0, AY1 = 2560, 4240, 340, 980          # award extent in w034 iso px
RX0, RY0 = 2460, 240                                  # origin of the shipped reference crop


def r(a, b):
    m = ndimage.binary_erosion((a > 0) & (b > 0), iterations=8)
    a = ndimage.gaussian_filter(a.astype(np.float64), 4)[m]; b = ndimage.gaussian_filter(b.astype(np.float64), 4)[m]
    a -= a.mean(); b -= b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12)), int(m.sum())


ref = np.asarray(Image.open(refp).convert('L'))[AY0 - RY0:AY1 - RY0, AX0 - RX0:AX1 - RX0]
m = np.asarray(Image.open(f'{out}/maps/w034_S.png').convert('L'))
res = {}
best = (-2, 0, 0, 0)
for dy in range(-8, 9, 2):
    for dx in range(-8, 9, 2):
        d = m[AY0 + dy:AY1 + dy, AX0 + dx:AX1 + dx]
        if d.shape != ref.shape:
            continue
        v, n = r(d, ref)
        if (dx, dy) == (0, 0):
            res['c1_r_shift0'] = round(v, 4); res['c1_pixels'] = n
        if v > best[0]:
            best = (v, dx, dy, n)
res['c1_r_best'] = round(best[0], 4); res['c1_best_shift_xy'] = [best[1], best[2]]
res['c1_pass'] = best[0] >= 0.95
cov = 0.0
for l in open(f'{out}/key.tsv'):
    c = l.rstrip('\n').split('\t')
    if c[0] == 'code' or c[1] != 'w034_S':
        continue
    x0, x1 = int(c[3]), int(c[5])
    cov = max(cov, max(0, min(x1, AX1) - max(x0, AX0)) / float(AX1 - AX0))
res['c2_best_w034_tile_cover'] = round(cov, 3); res['c2_pass'] = cov >= 0.5
s = open(scorep).read()
res['d_pass'] = ('positive B0042 w034_S x0-4006: candidate+ by 2 of 3' in s and 'positive B0291 w034_S x2003-4680: candidate+ by 3 of 3' in s
                 and 'null rule (<= 1 per reviewer, 17 nulls) True' in s)
res['pass'] = bool(res['c1_pass'] and res['c2_pass'] and res['d_pass'])
json.dump(res, open(f'{out}/demo_check.json', 'w'), indent=1)
print(json.dumps(res))
sys.exit(0 if res['pass'] else 1)
