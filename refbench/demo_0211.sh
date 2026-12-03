#!/bin/bash
# Known-answer demo of the refbench surface-distance benchmark on public PHerc0211 data (CPU only, a few minutes,
# downloads about 0.3 MB).    demo_0211.sh <out_dir>      env: PY = a Python with numpy, scipy, tifffile, Pillow
#
# Reference: v9, the winner's hand-refined mesh of the awarded PHerc0211 region (public open-data segment
# 20261028201525-crop1711-lines123-v9; downloaded here and checked against its sha256; never redistributed).
# Steps, each with a bar fixed before the first clean-checkout run:
#   KAT    shift_mesh.py moves v9 by +0.5 / +1.0 / -2.0 voxels along its normals; surf_dist.py (v9 award crop, rows 32:64,
#          cols 94:183) must read each back as median |d| within 0.02 voxel of the shift, coverage >= 0.99.
#   INIT   data/init_w034 (automatic surface: villa spiral fit + m7 snap + isometric re-grid, winding w034) and
#   M4     data/m4_s20 (init refined by lor.py with the shipped model data/m4_cap1, sigma 20, 3 iterations) are scored:
#          award crop median |d| (surf_dist.py) and devL median |d| (dev_eval.py, v9 rows 32:64 cols 0:92) must equal the
#          recorded values within 0.005 voxel: INIT award 1.642, devL 1.411; M4 award 1.667, devL 0.872.
#   MAP    dist_map.py writes the signed distance maps of INIT and M4 on the award crop (award_map.png, rows = INIT, M4).
# Writes <out>/{kat,score,dev_eval}.json, award_map.{png,json}, demo_summary.txt; exits 1 if any bar fails.
set -uo pipefail
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:?out_dir}; mkdir -p $OUT; OUT=$(cd $OUT && pwd)
PY=${PY:-python3}
V9URL=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz
D=$OUT/data; V9=$D/v9; mkdir -p $V9
get() { [ -s "$2" ] || curl -sfL --retry 3 -o "$2" "$1" || { echo "download failed: $1"; exit 2; }; }
for f in meta.json x.tif y.tif z.tif; do get $V9URL/$f $V9/$f; done
cat > $OUT/v9.expected.sha256 <<'EOF'
226a79efac5de59e45f21eba9488d70d98ca58881c05a6e64a6f7a104468ac20  meta.json
f0e5b5ddffa853112e730f43b02693cff69f7abbef12b16068786735fd774a6d  x.tif
258708247c94bec01c4563e66e14f9689421e6ce1ee51f6d50c566267a188d4e  y.tif
f8dc5b4c3a7e54bc27945d002bc3f7a617ee6be76ff960bde1653da2550b42ca  z.tif
EOF
(cd $V9 && sha256sum -c $OUT/v9.expected.sha256) || { echo "v9 differs from the benchmark reference"; exit 2; }
(cd $KIT/data && sha256sum init_w034/* m4_s20/* m4_cap1/*) > $OUT/data.sha256
: > $OUT/demo_summary.txt
fail=0
say() { echo "$*" | tee -a $OUT/demo_summary.txt; }
# KAT
: > $OUT/kat.json
for s in 0.5 1.0 -2.0; do
  $PY $KIT/shift_mesh.py $V9 $D/v9_sh$s --const $s > /dev/null || { echo "shift_mesh failed"; exit 3; }
  $PY $KIT/surf_dist.py $V9 32:64 94:183 $D/v9_sh$s >> $OUT/kat.json || { echo "surf_dist failed"; exit 3; }
done
r=$($PY - $OUT/kat.json <<'PY'
import json, sys
ok = True
for s, line in zip((0.5, 1.0, -2.0), open(sys.argv[1])):
    d = json.loads(line); e = abs(d['median_abs'] - abs(s)); good = e <= 0.02 and d['coverage'] >= 0.99
    ok &= good
    print(f"KAT shift {s:+.1f}: median |d| {d['median_abs']:.4f} signed {d['signed_median']:+.4f} coverage {d['coverage']:.3f} -> {'PASS' if good else 'FAIL'}")
print('KAT ' + ('PASS' if ok else 'FAIL'))
PY
); say "$r"; echo "$r" | grep -q '^KAT PASS$' || fail=1
# INIT and M4 scores
$PY $KIT/surf_dist.py $V9 32:64 94:183 $KIT/data/init_w034 --json $OUT/award_init.json > /dev/null || { echo "surf_dist failed"; exit 3; }
$PY $KIT/surf_dist.py $V9 32:64 94:183 $KIT/data/m4_s20 --json $OUT/award_m4_s20.json > /dev/null || { echo "surf_dist failed"; exit 3; }
$PY $KIT/dev_eval.py --v9 $V9 $KIT/data/init_w034 $KIT/data/m4_s20 > $OUT/dev_eval.json || { echo "dev_eval failed"; exit 3; }
r=$($PY - $OUT <<'PY'
import json, sys
o = sys.argv[1]; dev = json.load(open(f'{o}/dev_eval.json'))
exp = {'init_w034': (1.642, 1.411), 'm4_s20': (1.667, 0.872)}
ok = True; score = {}
for k, (ea, ed) in exp.items():
    a = json.load(open(f'{o}/award_{"init" if k == "init_w034" else k}.json'))['median_abs']
    d = dev['devL']['init' if k == 'init_w034' else k]['med_abs']
    tb = dev['devTB']['init' if k == 'init_w034' else k]['med_abs']
    good = abs(a - ea) <= 0.005 and abs(d - ed) <= 0.005; ok &= good
    score[k] = dict(award_median_abs=round(a, 4), devL_median_abs=d, devTB_median_abs=tb)
    print(f"{k}: award crop {a:.4f} (recorded {ea}) devL {d:.3f} (recorded {ed}) devTB {tb:.3f} -> {'PASS' if good else 'FAIL'}")
json.dump(score, open(f'{o}/score.json', 'w'), indent=1)
print('SCORES ' + ('PASS' if ok else 'FAIL'))
PY
); say "$r"; echo "$r" | grep -q '^SCORES PASS$' || fail=1
$PY $KIT/dist_map.py $V9 32:64 94:183 $OUT/award_map $KIT/data/init_w034 $KIT/data/m4_s20 > $OUT/award_map.log 2>&1 \
  && say "MAP written: award_map.png (rows: init_w034, m4_s20; red = d > 0, blue = d < 0, clip +-5 voxels; d as in README)" \
  || { say "MAP FAIL"; fail=1; }
if [ $fail -eq 0 ]; then say "REFBENCH DEMO PASS"; exit 0; fi
say "REFBENCH DEMO FAIL"; exit 1
