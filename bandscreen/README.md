# bandscreen: screen a whole band of a scroll for text, blind

`bandscreen/` searches a horizontal band of a scroll (about 1 to 1.4 cm of z, every winding) for visible text and leaves
the "is this writing?" decision to blind reviewers who also see null tiles. Steps:

1. **Fit**: villa `fit_spiral` fits all windings of the band. This step is documented below; the demo does not run it.
2. **Snap** (`snap_band.sh`, `snap.py`): moves each winding along its normals onto the nearest sheet of the public m7
   surface prediction, by at most 15 voxels, then re-renders the prediction on the snapped mesh to measure what is left.
3. **Keep** (`band_keep.py`): keeps windings whose re-render has a median residual of ≤ 4 voxels, with a sheet found at
   ≥ 50% of nodes.
4. **Re-grid** (`../isoregrid/iso_regrid.py`): makes each kept winding isometric (spiral-fit windings are regular in
   angle, not in arc length; see `isoregrid/`).
5. **Depth order** (`frame_sign.py`): reads the depth order from geometry. The grid normal is checked against the radial
   direction from the scroll's public umbilicus.
6. **Map** (`band_studio.sh`, `studio_infer.py`): renders each winding whole with VC3D and runs the Studio soft-loss ink
   model (the PHerc0211 First Letters winner's public model). Every n-th winding also gets a **null map**: the same model on
   the same papyrus, 15 voxels off the surface.
7. **Sheets** (`band_sheets.py`): cuts all maps and nulls into 37.5 mm tiles at one physical scale, shuffles them, codes
   them and lays them out on contact sheets. The key stays with the operator.
8. **Review and score** (`brief_template.md`, `screen_score.py`): three reviewers grade every tile, each in a fresh
   context without the key. A tile graded *candidate* (≥ 3 letter-like forms in a row) by ≥ 2 of 3 reviewers is a hit.
   The review is valid only if each reviewer grades at most 5% of the null tiles candidate (at most 1 if there are fewer
   than 20).

A hit is a place to follow up with controls (depth ±1, off-surface, depth shuffle; see `followup/` and `herculex/`). It
is not a reading.

## Known answer: PHerc0211 (awarded, not prize-eligible)
We ran the full pipeline on one PHerc0211 band (z 8000–9100; villa `fit_spiral` at d63d3e968, 118 windings). The
winding w034 holds the awarded First Letters row. Its place was located before any sheet was viewed and nobody marked it
(`results/bandscreen-0211/stageS/award_locate.json`).

- 91 of 118 windings passed the keep test; w097–w123 failed the found-sheet test. 87 gave maps, plus 5 null maps
  (w010, w030, w050, w070, w090). The four outermost windings render empty because they lie outside the masked volume.
- 308 tiles (17 null) on 26 sheets. The reviewers were three Claude Opus 5.5 agents (Anthropic, image input), each in a
  fresh context with the brief in `brief_template.md`.
- **Both award tiles were hits**: B0291 by 3 of 3 reviewers and B0042 by 2 of 3. Null tiles graded candidate: 0, 1 and 0
  per reviewer (the one is a blob row along the 96 px inference tile grid). The other hits were 1 row in w032 and 1 tilted
  row in w092, seen in 3 overlapping tiles. Text elsewhere in PHerc0211 is expected. No reviewer read a line ('strong').
- Cost: 87 windings and 673 Mpx of valid map took 3.3 h on one H100 MIG 1g.10gb slice (Studio 11220 s, render 579 s).

`results/bandscreen-0211/stageS/` holds the key, the keep list, the award location and the three grade files.
`python3 bandscreen/screen_score.py results/bandscreen-0211/stageS/key_0211.tsv results/bandscreen-0211/stageS/grades_R{1,2,3}.tsv --positive B0042,B0291`
reproduces the scoring.

## Known answers on two more awarded scrolls: PHerc0343 and PHerc0846B (v0.10)
Both scrolls were awarded First Letters prizes in 2026 and are no longer prize-eligible. We screened one band of each with
the same pipeline (steps 2–8: m7 snap, keep, re-grid, depth order, Studio soft-loss at stride 96, 37.5 mm tiles, three
fresh Claude Opus 5.5 reviewers with `brief_template.md`). The fits were archived villa `fit_spiral` runs from before the
2026-11 fitter refactor, not d63d3e968. The award tiles were fixed by `award_tiles.py` from meshes and the key alone,
before any grade was read.

**Award-tile rule** (`award_tiles.py`): take the winner's mesh nodes under the awarded letters as the reference. For every
kept winding, find the nearest winding node of each reference node. The award winding is the ONE winding with the largest
share of reference nodes within 15 voxels. The check is valid only if that share is ≥ 50%. Award tiles are that winding's
tiles holding ≥ 50% of the award extent in x. One winding is picked because neighbouring windings of a fit can lie within
10 voxels of the award sheet. On the PHerc0211 band above, the rule returns w034 (98.6%) and tiles B0042 and B0291, the
established answer. `award_blocks.py` describes a band that fails the rule.

| | PHerc0343 | PHerc0846B |
|---|---|---|
| volume | 20250521140437, 8.64 µm, 116 keV | 20250804142305, 9.362 µm, 113 keV |
| band | z 9500–11000, 120 windings, all kept | z 4250–5750, 120 windings, 97 kept |
| award reference | winner's mesh ([Nieuwlaar/pherc343-first-letters](https://github.com/Nieuwlaar/pherc343-first-letters)), nodes under the 18 letter boxes | winner's grown mesh ([brkzak/Pherc0846B_submission](https://github.com/brkzak/Pherc0846B_submission)), nodes under the read lines |
| award winding | **w047**: 89.4% of reference nodes within 15 voxels (median 8.7) | **none**: best w026 holds 13.1% (median 79 voxels) → rule invalid |
| tiles | 388 (16 null) on 33 sheets | 253 (9 null) on 22 sheets |
| award tiles | **Q0263 and Q0327: hits by 3 of 3 reviewers** | — |
| all hits | 19 map tiles (w035–w049, w077, w099) | 0 (one reviewer marked one tile) |
| null tiles graded candidate | 0, 0, 0 | 0, 0, 0 |

`results/bandscreen-0343/w047_S_award_region.jpg` shows the award winding's Studio map over the award extent (stride 96,
no blending, 1/3 scale). The 17 other PHerc0343 hits were not followed up. Text there is expected: the winner's region
alone has 18 letter boxes.

**PHerc0846B is a fit failure, not a screen failure.** 63% of the award nodes lie within 15 voxels of *some* kept winding,
but the nearest winding changes across the region (w023 to w064; `results/bandscreen-0846b/award_blocks.txt`). The
archived fit crosses the award sheet instead of following it. All 97 of these windings passed the keep test, which
measures only the residual offset to the m7 prediction. A band with no hits is evidence against visible text only where
the fit follows the sheets.

**Caveats.** The PHerc0343 winner built their mesh with the same method on the same z range (villa spiral chain on
z 9500–11000, snapped to m7), so this checks the screen where a spiral fit is known to reach the text sheet. Studio's
training mixture includes "PHerc0343P" data from another scan volume. We did not check whether it covers this region. The
reviewers are LLM agents.

`award_demo.sh <out>` (CPU only, about 5 min) re-derives both award answers from public meshes. For PHerc0211 it re-derives
the answer from the five shipped fit windings, snapped and re-gridded as in `demo_0211.sh`. For PHerc0343 it uses the five
shipped re-gridded windings w045–w049 (`results/bandscreen-0343/iso/`). It then re-scores the shipped grades and checks the
expected values. The PHerc0846B band meshes are not shipped (97 windings); `results/bandscreen-0846b/` holds the rule output,
block table, key and grades.

**Clean-checkout result** (2026-12-02; commit dad40cb, CPU job with 8 cores; `results/bandscreen-award-demo/`): tests pass
(7 s, including the award-tile rule on synthetic windings) and `award_demo.sh` exits 0 in 93 s. PHerc0211: all 5 windings
kept; award winding w034 (98.6% of v9 nodes within 15 voxels; w035 95.0%, w033 87.4%), award tiles B0042 and B0291, graded
candidate by 2 and 3 of 3 reviewers. PHerc0343: award winding w047 (89.4%; w048 54.0%, w046 49.7%), award tiles Q0263 and
Q0327, each graded candidate by 3 of 3. Null rule met on both. The values equal those of the full runs.

## Demo (clean checkout)
`demo_0211.sh <out>` runs steps 2–7 on five shipped raw fit windings of that band (`data/fit_0211/w032`–`w036`). It then
checks the results with `demo_check.py`:

- (c1) The demo's w034 Studio map must match the full run's map over the award row's extent, with r ≥ 0.95. The full
  run's map is shipped as a crop in `results/bandscreen-0211/ref/`.
- (c2) A demo tile must cover ≥ 50% of the award row's x extent.
- (d) The shipped review must score as above.

**Clean-checkout result** (2026-11-28; one H100 MIG 1g.10gb slice, 4 CPU cores; `results/bandscreen-0211/demo/`):
- Tests pass (`python3 bandscreen/tests/test_bandscreen.py`, 5 s). The demo exits 0 in 700 s: the Studio download takes
  59 s, snap 59 s, re-grid 48 s, and render + Studio 525 s for 5 windings (23.5 Mpx; 54–57 s per map, 108–109 s for the two
  windings that also get a null map).
- Snap: residual median |offset| 0.5–1.5 voxels on the re-rendered prediction; all 5 windings kept. Re-grid: w034 column-edge
  distortion p95 1.256 → 0.051. Depth order: all 5 windings have grid-normal sign +1 (99.3–99.5% of nodes), so order S.
- (c1) The demo's w034 map matches the full run's map over the award extent at r 1.000 at shift 0 (blurred, as in
  `demo_check.py`). Unblurred, the maps differ by at most 6 of 255 grey levels (r 0.99995). As a check that the comparison
  separates maps, the demo maps of the neighbouring windings w033 and w035 give r 0.19 and 0.18 against the same crop.
- (c2) Two demo tiles of w034 (`D0005`, `D0009` in `key.tsv`) each cover 100% of the award row's x extent.
- (d) The shipped review scores as above (`stageS_score.txt`): award tiles B0291 3 of 3 and B0042 2 of 3, null rule met.

The demo does not re-run the blind review (it lays out 14 tiles, 4 of them null, on 2 sheets for one).

## Requirements
- **VC3D** command-line tools (`vc_render_tifxyz`). We used the release AppImage at f0e4410 (extract it and set
  `VC3D=<dir>/squashfs-root/AppRun`). The villa image `docker://ghcr.io/scrollprize/villa/volume-cartographer` ships the
  same tools.
- **`PY`**: Python with numpy, scipy, tifffile, zarr 2.x and pillow, for snap, re-grid, sheets and scoring.
- **`KPY`** (optionally wrapped by `WRAP`, for example an `apptainer exec --nv` prefix): Python with torch, numpy, pillow
  and zarr 2.x, for Studio. `safetensors` is optional; `studio_infer.py` has a reader for the format.
- **Studio**: `fetch_studio.sh <dir>` downloads `inference.py` and `model.py` from
  [priyankaranke/vesuvius-studio-multiscroll-cpt](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt)
  at 235e3be (MIT), plus the weights `studio-softloss-20261023-ema.safetensors` (release `studio-softloss-20261023`,
  893 MB, **CC BY-NC 4.0**). It checks the sha256 of all three.
- **Data**: streamed from the public Vesuvius Challenge open data: the CT volume, the
  `...-surface-m7-L0-th0.2.zarr` surface prediction and the umbilicus JSON of the scroll.
- **GPU**: Studio needs one; CPU works but is about 10x slower. The default batch of 16 fits a 10 GB H100 MIG slice (32 does not). Snap, re-grid and sheets are CPU only.

## Running a band
```bash
# 1. fit (villa spiral-fitting, d63d3e968; FIT_SPIRAL_CONFIG_OVERRIDES = fit_overrides.json + {"z_begin": Z0, "z_end": Z1})
#    -> meshes/fitted/wNNN (we used the published spiral-track database and lasagna normals of the scroll)
# 2.-4. snap, keep, re-grid
VC3D=... bash bandscreen/snap_band.sh meshes/fitted $PRED_ZARR_URL band/snap
python3 bandscreen/band_keep.py band/snap/snap_stats.jsonl band/keep          # keep.txt + parts keep_A.txt ... of 20
for w in $(cat band/keep.txt); do python3 isoregrid/iso_regrid.py band/snap/snapped/$w band/iso/$w --step 20; done
# 5. depth order: all +1 -> ORDER=S, all -1 -> ORDER=R
python3 bandscreen/frame_sign.py umbilicus.json band/iso/w0*
# 6. maps, one GPU job per part (resumable)
ORDER=S STUDIO_HF=studio/hf CKPT=studio/studio-softloss-20261023-ema.safetensors VC3D=... KPY=... \
  bash bandscreen/band_studio.sh band/iso $VOLUME_ZARR_URL band/keep_A.txt band/maps
# 7. sheets (move key.tsv away from the reviewers), 8. three blind reviews + scoring
python3 bandscreen/band_sheets.py band/maps band/keep.txt band/sheets --seed 1 && mv band/sheets/key.tsv band/key.tsv
python3 bandscreen/screen_score.py band/key.tsv R1/grades.tsv R2/grades.tsv R3/grades.tsv
```
`fit_overrides.json` holds the `fit_spiral` settings we changed from d63d3e968's defaults: tracks on, `grad_mag` dense
spacing, no outer shell, no patches, one flow stage. On an H100 MIG 2g.20gb slice, a 1500-slice band took about
1.3 h to fit.
At d63d3e968 a fit exports windings 10–129 only: `shell_outer_winding_idx` (default 130) bounds both the dense losses and
the exported range. For a large scroll, merge `fit_overrides_outer200.json` as well (index 200, gap-expander capacity 214 =
at least index + 3, 200 windings): on PHerc0175B z 11000–12500 that fit exported w010–w199, and 55 of the 70 windings past
w129 found the sheet in the snap step (`../results/bandscreen-campaign/README.md`, "Outer windings").

**Depth order.** VC3D's layer offsets follow the grid normal `d/dcol × d/drow`. Studio expects its 16 planes in one order
relative to the papyrus (`studio_infer.py`: S = offsets +8..−7, R = the mirror). `frame_sign.py` prints the sign of the
grid normal against the outward radial direction. On PHerc0211, sign +1 goes with order S, the order that shows the award
row. Sign −1 → R is the mirror case and is untested.

## Limits
- **Optimistic known answer.** The PHerc0211 winner most likely found the award row while viewing Studio maps, so Studio
  is at its best on that row. A row in another scroll can be invisible to Studio and still be real.
- **The reviewers are LLM agents.** Their grades are a screen, not a reading. Null tiles measure how often they grade
  noise as text; the known answer measures whether they catch one real row.
- **Coverage is the fit's.** Windings that fail the keep test are skipped (27 of 118 on PHerc0211). The snap only
  corrects up to 15 voxels. Where the fit jumps between sheets, a "winding" mixes sheets. Text on a skipped or mixed
  surface is missed. The keep test does not catch a fit that crosses sheets (PHerc0846B above). Where a known text sheet
  exists, check that one winding follows it (`award_tiles.py`) before reading a negative as "no text".
- **Tile grid.** The screen runs Studio at stride 96 without blending for speed, which leaves a faint 96 px block grid.
  Blob rows along it can look like text (the one null candidate above). Follow up hits at stride 64 with Hann blending
  (`STRIDE=64 BLEND=hann`).
- **Not tested in the demos:** the fit step, CPU-only Studio, the docker image, and Studio maps or reviews of PHerc0343 and
  PHerc0846B (shipped as results, not re-run).
