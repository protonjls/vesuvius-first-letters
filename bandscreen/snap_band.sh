#!/bin/bash
# Snap every winding of a fitted band onto the surface prediction (snap.py) and check the result.
#   snap_band.sh <fit_dir> <surface_pred_zarr_url> <out_dir>
# <fit_dir>: one tifxyz dir per winding (wNNN/{x,y,z}.tif + meta.json), e.g. villa fit_spiral meshes/fitted/.
# <surface_pred_zarr_url>: the scroll's public surface prediction, e.g.
#   .../<scroll>/representations/predictions/surfaces/<volume>-surface-20260413222639-surface-m7-L0-th0.2.zarr
# Per winding: VC3D vc_render_tifxyz of the prediction at grid resolution (--scale = mesh scale) with 2*MAXOFF+1 slices
# -> profile stack .npy -> snap.py snap -> re-render of the snapped mesh -> snap.py check (residual offsets).
# Normal sign: unless SIGN is set, chosen on the first winding by snapping with +1 and -1 and keeping the sign whose
# re-render residual median |off| is smaller (logged); used for the whole band.
# Output: <out_dir>/snapped/wNNN (tifxyz), <out_dir>/snap_stats.jsonl (one JSON line per winding), <out_dir>/snap.log.
# Resumable: windings with a stats line are skipped.
# Env: VC3D (command that runs VC3D tools, e.g. <AppImage dir>/squashfs-root/AppRun), PY (python with numpy, scipy,
#   tifffile, zarr 2.x), WORK (scratch dir, default a new temp dir), SIGN, MAXOFF (15), NCPU (4), CACHE_GB (8).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
FIT=$1; PURL=$2; OUT=$3
VC3D=${VC3D:?set VC3D}; PY=${PY:-python3}; MAXOFF=${MAXOFF:-15}; NCPU=${NCPU:-4}
T=${WORK:-$(mktemp -d)}; mkdir -p $T $OUT/snapped
L=$((2 * MAXOFF + 1)); STATS=$OUT/snap_stats.jsonl; LOG=$OUT/snap.log; touch $STATS
echo "snap_band $FIT -> $OUT pred=$PURL maxoff=$MAXOFF" | tee -a $LOG
VC() { env HOME=$T/home XDG_CACHE_HOME=$T/xdgcache XDG_CONFIG_HOME=$T/xdgconfig QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=$NCPU $VC3D "$@"; }
render() {  # render <mesh_dir> <out.npy>
  local sc; sc=$($PY -c "import json;print(json.load(open('$1/meta.json'))['scale'][0])")
  rm -rf $T/p.zarr
  VC vc_render_tifxyz --volume "$PURL" --group-idx 0 --scale $sc --segmentation $1 --num-slices $L --slice-step 1 \
     --cache-gb ${CACHE_GB:-8} --zarr-output $T/p.zarr > $T/render.log 2>&1 || { tail -3 $T/render.log; return 1; }
  $PY -c "
import zarr, numpy as np
a = np.asarray(zarr.open('$T/p.zarr', mode='r')['0']); np.save('$2', a)
" || return 1
}
SIGN=${SIGN:-$(grep -o '"sign": -\?[0-9]*' $STATS | head -1 | awk '{print $2}')}
for W in $(ls -d $FIT/w* | sort); do
  w=$(basename $W); grep -q "\"winding\": \"$w\"" $STATS && continue
  t0=$(date +%s)
  render $W $T/prof.npy || { echo "$w render failed" | tee -a $LOG; continue; }
  THR=$($PY -c "import numpy as np; a=np.load('$T/prof.npy', mmap_mode='r'); print(float(a.max())/2)")
  if [ -z "$SIGN" ]; then
    best=""; bestv=1e9
    for s in 1 -1; do
      $PY $HERE/snap.py snap $W $T/prof.npy $T/try$s --max-off $MAXOFF --thr $THR --normal-sign $s > /dev/null || continue
      render $T/try$s $T/chk$s.npy || continue
      v=$($PY $HERE/snap.py check $T/chk$s.npy --max-off $MAXOFF --thr $THR | $PY -c "import json,sys; print(json.load(sys.stdin)['median_abs_off'])")
      echo "$w sign $s residual median |off| $v" | tee -a $LOG
      if $PY -c "import sys; sys.exit(0 if float('$v') < float('$bestv') else 1)"; then best=$s; bestv=$v; fi
    done
    [ -n "$best" ] || { echo "sign test failed"; exit 6; }
    SIGN=$best; echo "normal sign $SIGN (thr $THR)" | tee -a $LOG
  fi
  $PY $HERE/snap.py snap $W $T/prof.npy $OUT/snapped/$w --max-off $MAXOFF --thr $THR --normal-sign $SIGN > $T/s.json \
    || { echo "$w snap failed" | tee -a $LOG; continue; }
  render $OUT/snapped/$w $T/chk.npy && C=$($PY $HERE/snap.py check $T/chk.npy --max-off $MAXOFF --thr $THR) || C='{}'
  $PY -c "
import json; s = json.load(open('$T/s.json')); s.update({'winding': '$w', 'check': json.loads('''$C'''), 'sign': $SIGN, 's': $(( $(date +%s) - t0 ))})
print(json.dumps(s))" | tee -a $STATS
  rm -rf $T/try* $T/chk*.npy
done
echo "snapped $(ls -d $OUT/snapped/w* 2>/dev/null | wc -l) windings -> $OUT/snapped" | tee -a $LOG
