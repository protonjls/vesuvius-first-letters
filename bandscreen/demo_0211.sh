#!/bin/bash
# Known-answer demo of the band screen on PHerc0211 (First Letters awarded 2026-11; not prize-eligible).
#   demo_0211.sh <out_dir>
# Input: data/fit_0211/w032-w036, five raw windings of a villa fit_spiral band of PHerc0211 (z ~8000-9100) that holds the
# awarded First Letters row in w034. Steps (all public data, streamed): snap onto the public m7 surface prediction ->
# keep list -> isometric re-grid (../isoregrid/iso_regrid.py) -> depth order from geometry (frame_sign.py + the public
# umbilicus) -> VC3D render + Studio soft-loss map of every kept winding (w032 and w036 also as off-surface nulls) ->
# anonymised review sheets + key -> demo_check.py (README 'Known answer').
# Env: VC3D, PY (numpy, scipy, tifffile, zarr 2.x, pillow), KPY + WRAP (torch for Studio; see band_studio.sh), STUDIO_DIR
#   (default <out_dir>/studio; fetched by fetch_studio.sh if absent), NCPU (4), WORK (scratch dir).
# GPU: about 10 min on an H100 MIG 1g.10gb slice; CPU-only runs work but take hours.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?out_dir}; mkdir -p $OUT
PY=${PY:-python3}; export PY
S3=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211
VOL=$S3/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr
PRED=$S3/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr
UMB=$S3/representations/umbilicus/20250821151803-umbilicus-20260808112626.json
STUDIO_DIR=${STUDIO_DIR:-$OUT/studio}
W=${WORK:-$(mktemp -d)}; mkdir -p $W
step() { echo "== $1 ($(date +%H:%M:%S))"; }
step "fetch Studio + umbilicus"
bash $HERE/fetch_studio.sh $STUDIO_DIR || exit 2
curl -fsS -o $OUT/umbilicus.json $UMB || exit 2
echo "b6da51b5e37a68aa3ac80c03a60d168480bf9a10a9bd48ec7126b25e2e3f6824  $OUT/umbilicus.json" | sha256sum -c || exit 2
step "snap"
WORK=$W/snap bash $HERE/snap_band.sh $HERE/data/fit_0211 $PRED $OUT/snap || exit 3
step "keep"
$PY $HERE/band_keep.py $OUT/snap/snap_stats.jsonl $OUT/keep | tee $OUT/keep.json || exit 3
step "iso re-grid"
mkdir -p $OUT/iso
for w in $(cat $OUT/keep.txt); do
  $PY $HERE/../isoregrid/iso_regrid.py $OUT/snap/snapped/$w $OUT/iso/$w --step 20 | tail -1 | sed "s/^/$w /" | tee -a $OUT/iso.log
done
step "depth order"
$PY $HERE/frame_sign.py $OUT/umbilicus.json $(sed "s#^#$OUT/iso/#" $OUT/keep.txt) | tee $OUT/frame.jsonl || exit 4
NPOS=$(grep -c '"sign": 1' $OUT/frame.jsonl); NALL=$(wc -l < $OUT/keep.txt)
if [ "$NPOS" -eq "$NALL" ]; then ORDER=S; elif [ "$NPOS" -eq 0 ]; then ORDER=R; else echo "mixed frame signs"; exit 4; fi
echo "order $ORDER ($NPOS of $NALL windings with sign +1)" | tee -a $OUT/frame.jsonl
step "render + Studio"
WORK=$W/studio ORDER=$ORDER NULLEVERY=4 STRIDE=96 BLEND=none STUDIO_HF=$STUDIO_DIR/hf \
  CKPT=$STUDIO_DIR/studio-softloss-20261023-ema.safetensors bash $HERE/band_studio.sh $OUT/iso $VOL $OUT/keep.txt $OUT/maps || exit 5
NMAP=$(ls $OUT/maps/w*.json 2>/dev/null | grep -vc report); NKEEP=$(grep -c . $OUT/keep.txt)
[ "$NMAP" -eq "$NKEEP" ] || { echo "maps for $NMAP of $NKEEP kept windings (see $OUT/maps/band.log)"; exit 5; }
step "sheets"
$PY $HERE/band_sheets.py $OUT/maps $OUT/keep.txt $OUT/sheets --order $ORDER --seed 1 --prefix D || exit 6
mv $OUT/sheets/key.tsv $OUT/key.tsv
step "score the shipped review + checks"
$PY $HERE/screen_score.py $HERE/../results/bandscreen-0211/stageS/key_0211.tsv \
  $HERE/../results/bandscreen-0211/stageS/grades_R{1,2,3}.tsv --positive B0042,B0291 | tee $OUT/stageS_score.txt
$PY $HERE/demo_check.py $OUT $HERE/../results/bandscreen-0211/ref/w034_S_x2460-4340_y240-1080.png $OUT/stageS_score.txt
rc=$?
step "done rc $rc"
exit $rc
