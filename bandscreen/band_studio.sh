#!/bin/bash
# Render every kept winding of a band WHOLE with VC3D and run the Studio soft-loss ink model on it (studio_infer.py).
#   band_studio.sh <iso_dir> <volume_url> <keep_list> <map_dir>
# <iso_dir>: one isometric tifxyz dir per winding (iso_regrid.py output); <volume_url>: the scroll's CT zarr (9.362 um);
# <keep_list>: one winding name per line (wNNN), in band order. The i-th kept winding (0-based) with i % NULLEVERY == 0 is
# also a null winding: rendered with N 47 and variants "<ORDER>,<ORDER>o+15" (o+15 = the same 16-layer window 15 voxels off
# the surface: same model, same papyrus, no ink layer); others N 17, variant "<ORDER>".
# Output: <map_dir>/<wNNN>_<variant>.png (uint8 = round(255 p)), <wNNN>_ct.png, <wNNN>_report.json, <wNNN>.json (pixel_mm, shape,
# render/studio seconds), <map_dir>/band.log, <map_dir>/timing.tsv. Resumable: skips windings whose <wNNN>.json exists.
# Env: VC3D (command that runs VC3D tools), KPY (python with torch, numpy, pillow, zarr 2.x; safetensors optional),
#   WRAP (prefix for KPY, e.g. "apptainer exec --nv img.sif"), STUDIO_HF (dir holding Studio's hf/inference.py and model.py),
#   CKPT (studio-softloss-20261023-ema.safetensors), ORDER (S), NULLEVERY (20), UM (9.362 voxel um), STRIDE (96),
#   BLEND (none), BATCH (16; 16 fits a 10 GB H100 MIG slice at bf16, 32 does not), DEVICE (cuda if nvidia-smi sees a GPU, else cpu), NCPU (4), CACHE_GB (10), WORK (scratch dir).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ISO=$1; URL=$2; KEEP=$3; MD=$4
VC3D=${VC3D:?set VC3D}; KPY=${KPY:-python3}; WRAP=${WRAP:-}; STUDIO_HF=${STUDIO_HF:?set STUDIO_HF}; CKPT=${CKPT:?set CKPT}
ORDER=${ORDER:-S}; NULLEVERY=${NULLEVERY:-20}; UM=${UM:-9.362}; NCPU=${NCPU:-4}
T=${WORK:-$(mktemp -d)}; mkdir -p $T $MD
if [ -z "${DEVICE:-}" ]; then DEVICE=cpu; nvidia-smi -L > /dev/null 2>&1 && DEVICE=cuda; fi
AMP=fp32; [ "$DEVICE" = cuda ] && AMP=bf16
echo "band_studio iso=$ISO url=$URL keep=$KEEP order=$ORDER nullevery=$NULLEVERY stride=${STRIDE:-96} blend=${BLEND:-none} device=$DEVICE" | tee -a $MD/band.log
[ -f $MD/timing.tsv ] || echo -e "winding\tN\tvariants\tH\tW\tmpx_valid\trender_s\tstudio_s" > $MD/timing.tsv
i=-1
while read -r w; do
  [ -z "$w" ] && continue; i=$((i + 1))
  [ -f $MD/$w.json ] && continue
  if [ $((i % NULLEVERY)) -eq 0 ]; then N=47; VARS="$ORDER,${ORDER}o+15"; else N=17; VARS="$ORDER"; fi
  t0=$(date +%s); rm -rf $T/sv.zarr
  env HOME=$T/home XDG_CACHE_HOME=$T/xdgcache XDG_CONFIG_HOME=$T/xdgconfig QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=$NCPU \
    $VC3D vc_render_tifxyz --volume "$URL" --group-idx 0 --scale 1 --segmentation $ISO/$w \
    --num-slices $N --slice-step 1 --cache-gb ${CACHE_GB:-10} --zarr-output $T/sv.zarr > $T/render.log 2>&1 \
    || { echo "$w render failed: $(tail -2 $T/render.log)" | tee -a $MD/band.log; continue; }
  t1=$(date +%s)
  $WRAP env PYTHONSAFEPATH=1 OMP_NUM_THREADS=$NCPU $KPY $HERE/studio_infer.py --sv $T/sv.zarr --hf $STUDIO_HF --ckpt $CKPT \
    --out $MD/$w --variants "$VARS" --batch ${BATCH:-16} --device $DEVICE --amp $AMP --stride ${STRIDE:-96} --blend ${BLEND:-none} \
    > $T/st.log 2>&1 || { echo "$w studio failed: $(tail -3 $T/st.log)" | tee -a $MD/band.log; continue; }
  t2=$(date +%s)
  grep -v "bind mounting" $T/st.log >> $MD/band.log
  $WRAP $KPY -c "
import json, numpy as np
from PIL import Image
a = np.asarray(Image.open('$MD/${w}_$ORDER.png').convert('L'))
d = dict(winding='$w', N=$N, variants='$VARS', shape=list(a.shape), pixel_mm=$UM / 1000.0, mpx_valid=float((a > 0).sum()) / 1e6,
         render_s=$((t1 - t0)), studio_s=$((t2 - t1)), order='$ORDER', stride=${STRIDE:-96}, blend='${BLEND:-none}')
json.dump(d, open('$MD/$w.json', 'w'))
print('\t'.join(str(x) for x in ['$w', $N, '$VARS', a.shape[0], a.shape[1], round(d['mpx_valid'], 3), $((t1 - t0)), $((t2 - t1))]))
" >> $MD/timing.tsv || echo "$w meta failed" | tee -a $MD/band.log
  echo "$w done N $N render $((t1 - t0)) s studio $((t2 - t1)) s" | tee -a $MD/band.log
done < $KEEP
echo "band done: $(ls $MD/w*.json 2>/dev/null | grep -vc report) windings" | tee -a $MD/band.log
