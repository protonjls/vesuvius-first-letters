#!/bin/bash
# Known-answer checks of the award-tile rule (award_tiles.py) on two awarded First Letters scrolls (neither is prize-eligible).
#   award_demo.sh <out_dir>        CPU only, about 5 min; streams public data; no GPU and no ink model.
# PHerc0211: snap the five shipped fit windings (data/fit_0211) onto the public m7 surface prediction, keep, isometric
#   re-grid (the first steps of demo_0211.sh); download the winners' hand-refined v9 mesh of the awarded region; run
#   award_tiles.py on its nodes rows 32:64, cols 94:183 (the awarded crop) against the shipped stage S review key
#   (../results/bandscreen-0211/stageS/key_0211.tsv). Expected: award winding w034; award tiles B0042 and B0291.
# PHerc0343: download the winner's mesh (github Nieuwlaar/pherc343-first-letters, pinned commit); run award_tiles.py on its
#   nodes rows 34:102, cols 36:273 (bounding box of the winner's 18 letter boxes) against five shipped iso windings of the
#   screen's band (../results/bandscreen-0343/iso: w045-w049 of the 120 kept) and the shipped review key. Expected: award
#   winding w047; award tiles Q0263 and Q0327 (the full 120-winding run gave the same: award_tiles_all120.json there).
# Both: screen_score.py of the shipped blind grades with the computed award tiles as --positive, then demo checks.
# Env: VC3D (VC3D tools command, as for snap_band.sh), PY (python with numpy, scipy, tifffile, zarr 2.x, pillow),
#   WORK (scratch dir), NCPU (4).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?out_dir}; mkdir -p $OUT
PY=${PY:-python3}; export PY
RES=$HERE/../results
W=${WORK:-$(mktemp -d)}; mkdir -p $W
step() { echo "== $1 ($(date +%H:%M:%S))"; }
get() { [ -s "$2" ] || curl -sfL --retry 3 -o "$2" "$1" || { echo "download failed: $1"; exit 2; }; }

step "PHerc0211: snap + keep + iso re-grid of the five shipped fit windings"
S3=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211
PRED=$S3/representations/predictions/surfaces/20250821151803-surface-20260413222639-surface-m7-L0-th0.2.zarr
WORK=$W/snap bash $HERE/snap_band.sh $HERE/data/fit_0211 $PRED $OUT/0211/snap || exit 3
$PY $HERE/band_keep.py $OUT/0211/snap/snap_stats.jsonl $OUT/0211/keep > $OUT/0211/keep.json || exit 3
mkdir -p $OUT/0211/iso
for w in $(cat $OUT/0211/keep.txt); do
  $PY $HERE/../isoregrid/iso_regrid.py $OUT/0211/snap/snapped/$w $OUT/0211/iso/$w --step 20 | tail -1 | sed "s/^/$w /" >> $OUT/0211/iso.log
done
step "PHerc0211: winners' v9 mesh"
V9=$S3/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz
mkdir -p $OUT/0211/v9
for f in meta.json x.tif y.tif z.tif; do get $V9/$f $OUT/0211/v9/$f; done
(cd $OUT/0211/v9 && sha256sum -c) <<'EOF' || exit 2
226a79efac5de59e45f21eba9488d70d98ca58881c05a6e64a6f7a104468ac20  meta.json
f0e5b5ddffa853112e730f43b02693cff69f7abbef12b16068786735fd774a6d  x.tif
258708247c94bec01c4563e66e14f9689421e6ce1ee51f6d50c566267a188d4e  y.tif
f8dc5b4c3a7e54bc27945d002bc3f7a617ee6be76ff960bde1653da2550b42ca  z.tif
EOF
step "PHerc0211: award tiles + shipped review"
$PY $HERE/award_tiles.py $OUT/0211/v9 32:64 94:183 $OUT/0211/iso $OUT/0211/keep.txt $RES/bandscreen-0211/stageS/key_0211.tsv \
  > $OUT/award_0211.json || exit 4
C211=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['codes'])" $OUT/award_0211.json)
$PY $HERE/screen_score.py $RES/bandscreen-0211/stageS/key_0211.tsv $RES/bandscreen-0211/stageS/grades_R{1,2,3}.tsv \
  --positive "$C211" > $OUT/score_0211.txt || exit 4

step "PHerc0343: winner's mesh"
GH=https://raw.githubusercontent.com/Nieuwlaar/pherc343-first-letters/e8370f1f88a211166056df62ea6fcfffe4a1063e
M343=$GH/outputs/concat_w047-w048_R5B2_z9500-11000.tifxyz
mkdir -p $OUT/0343/ref
for f in meta.json x.tif y.tif z.tif; do get $M343/$f $OUT/0343/ref/$f; done
(cd $OUT/0343/ref && sha256sum -c) <<'EOF' || exit 2
76dce1781a09108632d15711bc75f43ad963aeddf22b1426954b160638f87e7e  meta.json
8f31c8d7bc79ef79a39677274f0f80cbcc4066b5c92b8aa47e8b938b1f9d1fc4  x.tif
7d4161972cb7e90a0d6d8203040c2e515ce6fb29c172091b21facace315545fc  y.tif
04feacf27806f6653d85bb10b53068f0c37cecea209dc739a3b8b3b5c4363c65  z.tif
EOF
step "PHerc0343: award tiles + shipped review"
$PY $HERE/award_tiles.py $OUT/0343/ref 34:102 36:273 $RES/bandscreen-0343/iso $RES/bandscreen-0343/iso/keep5.txt \
  $RES/bandscreen-0343/key.tsv > $OUT/award_0343.json || exit 4
C343=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['codes'])" $OUT/award_0343.json)
$PY $HERE/screen_score.py $RES/bandscreen-0343/key.tsv $RES/bandscreen-0343/grades_R{1,2,3}.tsv \
  --positive "$C343" > $OUT/score_0343.txt || exit 4

step "checks"
$PY - $OUT <<'EOF'
import json, sys
o = sys.argv[1]; ok = True
for sc, w, codes in (('0211', 'w034', 'B0042,B0291'), ('0343', 'w047', 'Q0263,Q0327')):
    a = json.load(open(f'{o}/award_{sc}.json'))
    s = open(f'{o}/score_{sc}.txt').read().splitlines()
    pos = {l.split()[1]: int(l.split('by ')[1].split()[0]) for l in s if l.startswith('positive ')}
    nul = [l for l in s if l.startswith('null rule')]
    c1 = a['valid'] and list(a['award_windings']) == [w]
    c2 = sorted(a['codes'].split(',')) == codes.split(',')
    c3 = len(pos) == 2 and all(v >= 2 for v in pos.values())   # each award tile candidate+ by >= 2 of 3 (the hit rule)
    c4 = bool(nul) and nul[0].endswith('True')
    print(f'PHerc{sc}: award winding {list(a["award_windings"])} (expected {w}) {"OK" if c1 else "FAIL"}; '
          f'tiles {a["codes"]} (expected {codes}) {"OK" if c2 else "FAIL"}; '
          f'reviewers marking each award tile candidate+ {pos} {"OK" if c3 else "FAIL"}; null rule {"OK" if c4 else "FAIL"}')
    ok &= c1 and c2 and c3 and c4
print('ALL OK' if ok else 'CHECK FAILED')
sys.exit(0 if ok else 1)
EOF
rc=$?
step "done rc $rc"
exit $rc
