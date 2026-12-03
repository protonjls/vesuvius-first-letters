#!/bin/bash
# Re-run the shipped learned refiner (lor.py refine, model data/m4_cap1) on the shipped automatic surface data/init_w034 and
# check that it reproduces data/m4_s20 and its benchmark scores. CPU or GPU (torch picks CUDA when it sees one).
#   refine_demo.sh <out_dir>    env: PY = a Python with numpy, scipy, tifffile, torch, zarr 2, numcodecs;
#                               WORK = CT cache dir (default <out_dir>/work; needs ~3 GB free: the CT box around the init,
#                               init bbox +- 40 voxels of the public PHerc0211 volume 20250821151803, ~2.8 G voxels uint8,
#                               fetched once from the open-data S3 bucket and reused)
# Bars, fixed before the first clean-checkout run:
#   (1) the normal-orientation check picks sign +1 (as recorded: r_fwd 0.940 vs r_rev -0.288);
#   (2) the re-run lies within median |d| <= 0.05 voxel of the shipped data/m4_s20 over the whole surface (coverage >= 0.99);
#   (3) its v9 award-crop and devL median |d| equal the recorded 1.667 and 0.872 within 0.02 voxel.
# Writes <out>/m4_s20_rerun/ (tifxyz + refine_log.json), rerun_vs_shipped.json, award_rerun.json, dev_eval_rerun.json,
# refine_summary.txt; exits 1 if a bar fails.
set -uo pipefail
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:?out_dir}; mkdir -p $OUT; OUT=$(cd $OUT && pwd)
PY=${PY:-python3}; WORK=${WORK:-$OUT/work}; mkdir -p $WORK
V9URL=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz
V9=$OUT/data/v9; mkdir -p $V9
get() { [ -s "$2" ] || curl -sfL --retry 3 -o "$2" "$1" || { echo "download failed: $1"; exit 2; }; }
for f in meta.json x.tif y.tif z.tif; do get $V9URL/$f $V9/$f; done
cat > $OUT/v9.expected.sha256 <<'EOF'
226a79efac5de59e45f21eba9488d70d98ca58881c05a6e64a6f7a104468ac20  meta.json
f0e5b5ddffa853112e730f43b02693cff69f7abbef12b16068786735fd774a6d  x.tif
258708247c94bec01c4563e66e14f9689421e6ce1ee51f6d50c566267a188d4e  y.tif
f8dc5b4c3a7e54bc27945d002bc3f7a617ee6be76ff960bde1653da2550b42ca  z.tif
EOF
(cd $V9 && sha256sum -c $OUT/v9.expected.sha256) || { echo "v9 differs from the benchmark reference"; exit 2; }
t0=$(date +%s)
$PY $KIT/lor.py refine $KIT/data/m4_cap1 $WORK $KIT/data/init_w034 $OUT/m4_s20_rerun --iters 3 --sigma 20 --up 2 --margin 40 \
  2>&1 | tee $OUT/refine.log
[ -s $OUT/m4_s20_rerun/z.tif ] || { echo "refine failed"; exit 3; }
echo "refine wall $(( $(date +%s) - t0 )) s" | tee -a $OUT/refine.log
HW=$($PY -c "import tifffile, sys; s = tifffile.imread(sys.argv[1]).shape; print(f'0:{s[0]} 0:{s[1]}')" $KIT/data/m4_s20/z.tif)
$PY $KIT/surf_dist.py $KIT/data/m4_s20 ${HW% *} ${HW#* } $OUT/m4_s20_rerun --json $OUT/rerun_vs_shipped.json > /dev/null || exit 3
$PY $KIT/surf_dist.py $V9 32:64 94:183 $OUT/m4_s20_rerun --json $OUT/award_rerun.json > /dev/null || exit 3
$PY $KIT/dev_eval.py --v9 $V9 $KIT/data/init_w034 $OUT/m4_s20_rerun > $OUT/dev_eval_rerun.json || exit 3
$PY - $OUT <<'PY' | tee $OUT/refine_summary.txt
import json, sys
o = sys.argv[1]
lg = json.load(open(f'{o}/m4_s20_rerun/refine_log.json')); orient = lg[0]
rv = json.load(open(f'{o}/rerun_vs_shipped.json')); aw = json.load(open(f'{o}/award_rerun.json'))['median_abs']
dv = json.load(open(f'{o}/dev_eval_rerun.json'))['devL']['m4_s20_rerun']['med_abs']
b1 = orient['sign'] == 1.0
b2 = rv['median_abs'] <= 0.05 and rv['coverage'] >= 0.99
b3 = abs(aw - 1.667) <= 0.02 and abs(dv - 0.872) <= 0.02
print(f"(1) orientation sign {orient['sign']:+.0f} (r_fwd {orient['orient_r_fwd']:.3f}, r_rev {orient['orient_r_rev']:.3f}) -> {'PASS' if b1 else 'FAIL'}")
print(f"(2) re-run vs shipped m4_s20: median |d| {rv['median_abs']:.4f} p90 {rv['p90_abs']:.4f} coverage {rv['coverage']:.3f} -> {'PASS' if b2 else 'FAIL'}")
print(f"(3) re-run award crop {aw:.4f} (recorded 1.667), devL {dv:.3f} (recorded 0.872) -> {'PASS' if b3 else 'FAIL'}")
print('REFINE DEMO ' + ('PASS' if b1 and b2 and b3 else 'FAIL'))
PY
grep -q '^REFINE DEMO PASS$' $OUT/refine_summary.txt && exit 0 || exit 1
