# Band-screen campaign: 33 bands on 11 First Letters scrolls (November–December 2026)

This folder reports what happened when the [`bandscreen/`](../../bandscreen/) pipeline (v0.9, v0.10) was run end to end
on First Letters 2027 eligible scrolls nobody had read yet. It gives the yield per band, the cost per band, the
known-answer tests the screen passed and failed, and a calibration of the blind LLM readers used to judge the results.
Scope: the 11 scrolls this project has stopped screening. Bands of scrolls still under work are not listed.
Following the prize rules, locations of hits on eligible scrolls (winding, x, images) are withheld, even when the
hit was later judged not to be text.

## What ran on each band
1. A spiral fit of the band (about 1.5 cm of z, 120 full-turn windings around the scroll's umbilicus). Two sources:
   villa `fit_spiral` at commit d63d3e968, run by this project (PHerc0813, 0191, 0800, 0268, and PHerc0175B z 11000–12500,
   fitted out to winding 199, see "Outer windings" below); or the earlier fits left by a retired project (PHerc0490A/B,
   0483A/B, 0175A/B, 1218), which were made with an earlier version of villa `fit_spiral`.
2. `snap_band.sh`: each winding snapped to the public m7 surface prediction; `band_keep.py` keeps windings with a
   median residual of at most 4 voxels and a sheet found at 50% or more of nodes; `isoregrid` re-grids them; `frame_sign.py`
   picks the depth order.
3. `band_studio.sh`: the whole of every kept winding mapped with the Studio soft-loss ink model (stride 96, no blend,
   55 layers), plus an off-surface null map (15 voxels off the sheet) for every 20th winding.
4. `band_sheets.py`: all maps and nulls cut into 37.5 mm tiles at one scale and shuffled onto contact sheets.
5. Three blind reviewers (Claude Opus agents, fresh for each band) grade every tile; `screen_score.py` applies the
   fixed rules. A hit is a map tile graded candidate (3 or more letter-like forms in a row) by at least 2 of 3 reviewers.
   The review counts only if each reviewer grades at most 5% of null tiles as candidate (at most 1 below 20 nulls).
6. Gate (PHerc1218 and PHerc0175B z 11000–12500 bands only): a hit place went on only if at least one reviewer's note
   described 4 or more separated letter-sized forms in a row with letter-shaped strokes (not only bars, blobs, rings or
   arcs). The gate was added after 14 earlier places that passed controls all read below their bar.
7. Each hit place went to controls: the same model re-run at depth ±1 (should persist), 15 voxels off the sheet on
   both sides and on depth-shuffled input (should vanish), plus checks by eye against CT cracks and voids. Places that
   passed went to a blind letter count: 4 fresh Opus readers name letters on anonymised panels that mix the place,
   its off-surface null and known-text anchors (the PHerc0211 award image, its honourable mention, two Studio maps of
   the PHerc0211 award row and one more known-text map). The bar was the honourable-mention anchor + 1.0 legible
   letters, or the fit-surface award-row map − 0.5, whichever is higher (3.25–4.25 depending on the pack).

## Results
`bands.tsv` has one row per band: scroll, volume, z range, fit source, windings mapped, map and null tiles, null rule,
hit tiles, places taken to controls, the best mean blind legible count, the bar, and the outcome.

| scroll | bands | map tiles | hit tiles | places to controls | best blind legible (bar) |
|---|---|---|---|---|---|
| PHerc0813 | 7 | 2,772 | 8 | 6 | 1.50 (4.25) |
| PHerc0800 | 3 | 1,406 | 7 | 6 | ≤ 1.0 (3.75) |
| PHerc0175A | 3 | 1,354 | 8 | 4 | 1.25 (3.25) |
| PHerc0483A | 3 | 1,309 | 4 | 2 | 0.25 (3.50) |
| PHerc0191 | 3 | 1,383 | 0 | 0 | – |
| PHerc0268 | 3 | 1,400 | 0 | 0 | – |
| PHerc0483B | 3 | 1,359 | 0 | 0 | – |
| PHerc0490A | 2 | 895 | 0 | 0 | – |
| PHerc0490B | 2 | 786 | 0 | 0 | – |
| PHerc1218 | 2 | 510 | 2 | 1 | 0.25 (3.75) |
| PHerc0175B | 2 | 1,275 | 1 | 0 (failed the gate) | – |
| **total** | **33** | **14,449** | **30 (0.21%)** | **19** | **none reached its bar** |

- 19 of the 33 bands had no hit. One of those (PHerc0800 z 9500–11000) failed the null rule (two reviewers graded
  null tiles as text), so its review is not a valid negative.
- Of the 19 places taken to controls, 4 failed them (forms present off the sheet, or wrapped around a CT void or
  crack). The other 15 passed and were blind-counted: the best read 1.50 mean legible letters; no place reached the
  honourable-mention anchor of its own pack (2.00–3.25 legible).
- The one hit of PHerc0175B z 11000–12500 failed the gate: two reviewers graded it candidate, but both described a
  tangle of arcs with irregular gaps.
- For comparison, the same pipeline on the awarded scrolls gives 2.1% hit tiles on PHerc0211 and 5.1% on PHerc0343
  (19 of 372), with the award rows among the hits (see `../bandscreen-0211`, `../bandscreen-0343`).
- Unanimous screen votes did not predict legibility: places graded candidate by 3 of 3 reviewers read 0.00, 0.25, 0.25
  and 1.25 in the blind count.

## What a zero-hit band does and does not show
- It is a negative for this instrument only: one spiral fit, snapped to m7, one ink model (Studio soft-loss), LLM
  reviewers.
- It holds only where the fit follows the papyrus sheets. On awarded PHerc0846B an earlier (pre-refactor) fit of the
  award band did not follow the award sheet (best winding 13% of the winner's nodes within 15 voxels), and the screen
  flagged nothing (`../bandscreen-0846b`). The keep test did not catch that. Seven of the scrolls here (PHerc0490A/B,
  0483A/B, 0175A/B, 1218) use fits of that earlier kind; whether they follow the sheets was not checked.
- Each band covers about 1.5 cm of z and the 120 windings of its fit (190 for PHerc0175B z 11000–12500). Outer windings
  beyond the fit, and the rest of the z range, are not covered. A rough estimate (enclosed area of the outermost winding against the scroll's
  cross-section, times z share) puts the screened share of the papyrus at 6–30% per scroll for the archive-fit scrolls.
  Treat that as an order of magnitude.

## Outer windings
- villa `fit_spiral` at d63d3e968 exports windings 10–129 by default: the setting `shell_outer_winding_idx` (default 130)
  sets both the winding bound of the dense losses and the exported winding range (`spiral_helpers.py`). Every band above
  except one was fitted or archived with 120 windings.
- On a large scroll the papyrus goes further. For PHerc0175B z 11000–12500 we set `shell_outer_winding_idx` 200,
  `model_gap_expander_capacity_windings` 214 (must be at least the index + 3) and `model_gap_expander_num_windings` 200
  (`bandscreen/fit_overrides_outer200.json`, merged with `fit_overrides.json`). The fit exported 190 windings (w010–w199)
  in 49 min on an H100 MIG 2g.20gb slice. 55 of the 70 windings past w129 found the sheet on at least 50% of their nodes
  and were mapped, so a default fit of this band would have left those windings unscreened.
- Not checked: whether later villa versions keep this default, and how well the outer windings follow the sheets.

## Known answers for the screen
| awarded scroll | fit | outcome |
|---|---|---|
| PHerc0211 (113 keV) | villa d63d3e968 | both award-row tiles hits (3/3, 2/3); nulls 0/1/0 |
| PHerc0343 (116 keV) | archive fit, same method and z window as the winner's | both award tiles hits (3/3, 3/3); 0 null tiles graded as text |
| PHerc0846B (113 keV) | archive fit that misses the award sheet | 0 hits: a test of the fit, not of the screen |

## Blind LLM readers under-read
- On the PHerc0846B winner's published reader-v3 map (three rows of awarded text, 40 × 14 mm), 4 fresh Opus readers
  named 3.50 legible letters on average, at both 25 and 50 px/mm. Its off-surface null read 0.
- On the PHerc0211 award image (11 letters read by the papyrologists), packs of 4 such readers named 3.25–4.75 on average
  (one value per pack), and 2.00–3.25 on the honourable-mention image of the same region.
- So a blind LLM count is not a letter count. It is useful relative to known-text anchors in the same pack, which is
  why every bar above is set from anchors, never as an absolute number.

## Cost per band (H100 MIG 1g.10gb slice = 1/7 of an H100)
| step | cost |
|---|---|
| snap + keep + re-grid | 1.2–2.1 h on 8 CPU cores, ~45 GB RAM (4.1 h, 65 GB for the 190-winding PHerc0175B band) |
| Studio maps of all kept windings + nulls | 5.7–9.6 h on a 1g.10gb slice (mean 7.5 over the first 30 bands; 14.1 h for the 175 windings kept in the PHerc0175B z 11000–12500 band), split into 6–9 array tasks |
| contact sheets | ~2 min on 2 CPU cores |
| blind review | 3 LLM reviewers × 31–45 sheets |
| controls per place | 0.3–0.9 h on a 1g.10gb slice (7 variants of one 4340-px window) |
| blind letter count per pack | 4 LLM readers, 7–18 panels |

## Reproduce the table
```
python3 results/bandscreen-campaign/tabulate.py
```
It re-scores the 19 zero-hit bands from their shipped blind key and grades (`zero_hit/<band>/key.tsv`,
`grades_R1..3.tsv`) with `bandscreen/screen_score.py` and checks tile counts, null counts, null rule and "no hit"
against `bands.tsv`, then prints totals (Python 3 standard library only; output in `tabulate_output.txt`). The hit
bands' keys and grades are withheld because they locate places on eligible scrolls. Their rows come from the
project's own records.

## Who this helps
- Teams choosing where to search for first letters: which bands of these 11 scrolls have been screened by one
  automatic pipeline, how many windings, and what came out. A zero-hit band here is a reason to change the fit or the
  model, not proof the band is blank.
- Teams planning compute: about 7.5 slice-hours (≈ 1.1 H100-hours) of ink inference and 1–2 CPU hours per
  1.5 cm band, and at most 0.9 slice-hours per follow-up place.
- Anyone using LLM agents to judge ink maps: blind readers named 3.25–4.75 letters on an award image in which the
  papyrologists read 11, unanimous screen votes did not predict legibility, and a null rule caught one invalid review.

## Limits
- The reviewers and readers are LLM agents (Claude Opus), not papyrologists. Their judgements are proposals to verify.
- One ink model (Studio soft-loss) maps every band. A second model family was not run on the bands.
- Fit-follow was measured on the known-answer scrolls only.
