# refbench/: how far is an automatic surface from the hand-refined sheet? A benchmark and a negative result on PHerc0211

Automatic surfaces (spiral fits, snapped meshes, grown patches) usually sit near the papyrus sheet but not on it. On the
awarded PHerc0211 First Letters row we measured how much that costs. With the same ink model (Studio soft-loss), a
spiral-fit surface 1.7 voxels (median) from the awardees' hand-refined mesh read 3.00 legible letters in a blind count. The
hand-refined mesh itself read 4.25. (Counts are means of 4 blind LLM readers, Claude Opus, on the same crops; they are a
project instrument, not the papyrologists' reading.) Refining an automatic surface onto the sheet from CT alone would
therefore help both ink detection and unwrapping.

This kit measures that distance with sub-voxel precision. It fixes a public reference and a dev/test split, and ships an
automatic starting surface. It also ships the best CT-only refiner we built: `lor.py`, a small CNN that predicts the offset
to the sheet along the surface normals. That refiner **did not reach our target**. Our target was a median ≤ 0.5 voxel from
the hand-refined mesh on the awarded row; the refiner reached 0.87 on held-out dev rows and 1.67 on the awarded row, where
the unrefined surface already scores 1.64. The numbers, the reasons we found, and what would change the conclusion are
below, so the next refiner can be scored on the same ground.

## Reference and regions
- **v9**: the awardees' hand-refined mesh of the awarded PHerc0211 region, on the open-data bucket as
  `PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz`
  (86 × 300 nodes, 20 voxels apart; volume `20250821151803`, 9.362 µm). The demos download it and check its sha256; it is
  not redistributed here.
- **award crop** = v9 rows 32:64, cols 94:183: the awarded text row. **Test only**: never train or tune on it.
- **devL** = v9 rows 32:64, cols 0:92: the same row band, left of the award crop. Held-out dev region.
- **devTB** = v9 rows 0:32 and 64:end, all columns, restricted to samples where the starting surface lies within 6 voxels
  of v9 (same sheet). `lor.py` trains here, so devTB is a training-region number, not a held-out one.

## Distance D
`surf_dist.py <ref> <rows> <cols> <tgt>`: the reference region is densified bilinearly to 1-voxel samples p (as a renderer
sees the mesh). The target is densified the same way, with per-sample unit normals n = ∂/∂col × ∂/∂row. For each p, take
the nearest target sample q; then d = (p − q) · n_q (point-to-plane). The tool reports the median |d| (**D**), the signed
median, percentiles, the share within 0.5 / 1 / 2 voxels, and coverage. A sample is uncovered when its nearest target point
is the target's border. Sign: d > 0 means the reference lies on the +n side of the target.

Known answer (in `demo_0211.sh`): v9 moved by +0.5, +1.0 and −2.0 voxels along its normals with `shift_mesh.py` reads back
as D = 0.4995, 0.9989 and 1.9979.

## Files
| file | what it does |
|---|---|
| `surf_dist.py` | Distance D of a target surface to a reference region (above). One JSON line; `--json` writes it too. |
| `dev_eval.py` | `dev_eval.py --v9 <v9> <init> <cand> [...]`: devL and devTB numbers (n, median \|d\|, signed median, p90, share ≤ 0.5 / 1, MAD) for the start surface and each candidate. It never scores the award crop. |
| `dist_map.py` | `dist_map.py <ref> <rows> <cols> <out prefix> <tgt> [...]`: signed d mapped onto the reference grid. Writes a PNG (one row per target; pink d > 0, violet d < 0, grey 0, clipped at ±5 voxels) and block medians over 2 × 10 node blocks (~40 × 200 voxels). |
| `shift_mesh.py` | `shift_mesh.py <in> <out> [--const D] [--field-amp A --field-sigma S --seed K]`: moves a tifxyz along its normals by a constant and/or a smooth random field. Use it for known-answer tests and for injected-error tests of a refiner. |
| `lor.py` | Learned offset regressor, CT only. `train`: on a reference mesh (v9 outside the award crop) displaced by random smooth fields. `refine`: iterated predict → Gaussian-smooth → move nodes along normals. Details below. |
| `refine.py`, `ctbox.py` | CT box fetch from the public zarr (threaded HTTPS, cached as one `.npy`), normals and densify helpers. `refine.py` is also the CT template-matching refiner (M1 below). |
| `data/init_w034/` | The automatic start surface: villa `fit_spiral` winding w034 of PHerc0211, snapped to the m7 surface prediction and re-grid isometrically (`isoregrid/`), cropped to the v9 region (67 × 222 nodes, 3.2 cm²). |
| `data/m4_cap1/` | `lor.py` model (width 40, 16,000 steps; `model.pt` sha256 `f6757f1e…`) and its `train.json` (arguments, normalisation, training log). |
| `data/m4_s20/` | `data/init_w034` refined by `lor.py` with that model (σ 20, 3 iterations, 2× node upsampling). |
| `demo_0211.sh` | CPU demo (about 1.5 min): download v9, check its sha256, run the shift known-answer test, score `init_w034` and `m4_s20`, and write the award-crop distance maps. Bars are fixed in its header. |
| `refine_demo.sh` | Re-runs `lor.py refine` with the shipped model on `init_w034` and checks that the output matches `m4_s20` and its scores. CPU or GPU. It downloads a ~2.8 G-voxel CT box (uint8) once. |
| `tests/test_refbench.py` | Synthetic tests (cylinder patch): constant shifts read back to 0.02 voxel, a smooth random field reads back, and `dist_map.py` agrees with `surf_dist.py`. |

## Results (median |d| to v9, voxels)
| surface | devL (held out) | award crop (test) | source |
|---|---|---|---|
| start: fit + m7 snap + isometric re-grid, w034 (`data/init_w034`) | **1.411** | **1.642** | this kit (`demo_0211.sh`) |
| unsnapped fit, w034 | – | 1.71 | project record |
| M0 VC3D `vc_objrefine`, 48 settings | worse than start (MAD ≥ 1.36 vs 0.90) | – | project record |
| M1 CT template matching (`refine.py`, 7 settings) | 1.04 | – | project record |
| M4 `lor.py` width 24, 4,000 steps | 1.01 | – | project record |
| M4 `lor.py` width 40, 16,000 steps, σ 20 (`data/m4_s20`) | **0.872** | **1.667** | this kit (`demo_0211.sh`, `refine_demo.sh`) |
| the awardees' earlier hand revision v6 | 0.524 | 0.854 | project record (v6 is not on the open-data bucket) |

"Project record" rows were measured with the same `surf_dist.py` and `dev_eval.py`, but their inputs are not in this kit.
The award crop was scored for 2 frozen versions only (σ 20 and, after the miss, σ 6: 1.813), so it was never used for
selection.

### Why the award crop is harder (diagnostic, from the distance maps)
- On devL most of the start surface's error is one uniform offset (signed median +1.27). Refinement removes it: the share
  of 40 × 200-voxel blocks off by more than 2 voxels falls from 18% to 3%.
- On the award crop the error has structure at the scale of a block: contiguous bands up to ±5 voxels over hundreds of voxels,
  with 31% of blocks off by more than 2 voxels. Refinement keeps that pattern (32% of blocks; block correlation with the start
  surface 0.80) and only shifts the surface by about −0.9 voxel overall.
- The awardees' own two revisions differ most on the award crop (v6 vs v9: 0.85 there, 0.52 on devL). The 0.5 target is
  tighter than the hand refiner's own change between revisions in that region.
- Limits of CT-only estimation, measured along v9's own normals: the best per-ray CT position estimator (template NCC,
  σ 40) errs by a median 0.43 voxel. Together with the start surface's residual, that predicts ≥ 0.75 after refinement for
  the template family. M1 and M4 converge to similar CT surfaces about 1 voxel from v9, and 0.63 voxel from each other.

Untested explanations: v9 on the award crop may follow the ink-bearing layer or the refiner's reading judgement rather than a
CT feature a model can learn from the rest of v9; the start surface may have local sheet-face errors larger than the
training displacement range; the CNN's receptive field may be too small for corrections at the scale of a block.

### What would change the conclusion
- A reference that is not one person's refinement of one sheet, such as several independent hand refinements of the same
  region or a synthetic CT with a known surface. Either would separate reference noise from method error.
- A refiner that corrects block-scale (hundreds of voxels) offsets of ±3–5 voxels on held-out data. Test it before any
  award-crop scoring: inject such a field into v9 with `shift_mesh.py --field-amp 5 --field-sigma 10` and score the
  devTB/devL rows.

## Scoring your own refiner
1. Run it on `data/init_w034`. The CT is the public PHerc0211 volume
   `PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr`, level 0, in volume voxel coordinates (x, y, z as in
   the tifxyz).
2. Score devL: `python3 dev_eval.py --v9 <v9 dir> data/init_w034 <your surface>`. Tune on devL and devTB only.
3. Score the award crop once, for the frozen version: `python3 surf_dist.py <v9 dir> 32:64 94:183 <your surface>`.
4. Optionally run `dist_map.py` on both regions and look at the block structure.
`demo_0211.sh` leaves a checked v9 copy in `<out>/data/v9`.

## lor.py in short
- Input: CT sampled trilinearly along the surface normals at offsets −12…+12 voxels (1-voxel steps), on the surface's
  1-voxel grid, normalised by the region's mean and standard deviation.
- Network: 3D conv encoder (3 × [two 3×3×3 conv + BN + ReLU, pool depth 2]) → depth folded into channels → 2D dilated
  conv head → one offset per surface pixel.
- Training pairs come from the reference only. The sampling surface is v9 displaced by a random smooth field (constant, tilt
  and bump); the target is minus that field. The training region is v9 outside the award crop plus a margin, and outside
  devL (validation). No ink-model output is used.
- `refine`: 3 iterations of predict → masked Gaussian smoothing (σ voxels) → move nodes along their normals (clip ±4 per
  iteration). A mean-profile check picks the normal orientation.
- Training the shipped model took about 1 GPU-hour on an H100 MIG 2g slice:
  `lor.py train <v9> <work> <out> --width 40 --patch 64 --batch 24 --steps 16000 --lr 1e-3`. The demos do not re-train.

## Reproduce
```
python3 refbench/tests/test_refbench.py                       # synthetic, ~10-30 s
bash refbench/demo_0211.sh /tmp/refbench_demo                 # CPU, ~1.5 min, ~0.3 MB download
WORK=/fast/tmp bash refbench/refine_demo.sh /tmp/refbench_ref # CPU or GPU, ~2.8 GB CT box download
```
Requirements: Python 3 with numpy, scipy, tifffile, Pillow; `refine_demo.sh` and `lor.py` also need torch, zarr 2 and
numcodecs. Tested with Python 3.11, numpy 1.25, scipy 1.11, tifffile 2025.5, torch 2.5.1, zarr 2.18.

Clean-checkout runs (`results/refbench-0211/`, commit 6b0acf9): tests ok and both demos PASS on 8 CPU cores (demo 88 s,
refine 760 s) and on 4 cores plus an H100 MIG 1g.10gb slice (demo 72 s, refine 142 s including the CT download). On the
GPU (bf16, as the model's original run) the re-run reproduces `data/m4_s20` exactly (median |d| 0.0000). On CPU (fp32) it
lands a median 0.008 voxel from it (award crop 1.670 vs 1.667, devL 0.872).

## License and data
The code is under the repository's MIT license. `data/` holds surfaces and a model derived from Vesuvius Challenge open
data (CT of PHerc0211; the model was trained against the awardees' public v9 mesh). Use them under the open data's terms
(CC BY-NC 4.0). Credit for v9 goes to the PHerc0211 First Letters awardees.
