# Band screen known answer: PHerc0343 (awarded First Letters 2026-10; not prize-eligible)
Band z 9500–11000 of volume 20250521140437 (8.64 µm, 116 keV), archived villa `fit_spiral` fit (pre-2026-11 refactor), 120
windings snapped onto the public m7 surface prediction (all kept), re-gridded, Studio soft-loss maps at stride 96 (order S;
6 off-surface null maps), 37.5 mm tiles, three fresh Claude Opus 5.5 reviewers with `bandscreen/brief_template.md`.
See `bandscreen/README.md`, section "Known answers on two more awarded scrolls".

| file | content |
|---|---|
| `award_tiles_all120.json` | `award_tiles.py` on all 120 kept windings, winner's mesh rows 34:102, cols 36:273 (computed before any grade was read): award winding w047, tiles Q0263 + Q0327 |
| `key.tsv` | tile key: code, source winding (`_S` map, `_So+15` null), tile box in map px, sheet, slot |
| `grades_R1.tsv` … `grades_R3.tsv` | the three blind reviews (code, grade, where, notes) |
| `screen_score.txt` | `screen_score.py key.tsv grades_R{1,2,3}.tsv --positive Q0263,Q0327` |
| `keep.txt`, `frame.jsonl` | keep list; `frame_sign.py` output (all +1 → order S) |
| `iso/w045`–`w049`, `iso/keep5.txt` | five re-gridded windings around the award winding, used by `bandscreen/award_demo.sh` |
| `w047_S_award_region.jpg` | Studio map of w047 over the award extent (map px x 100–4960, y 560–2020, 1/3 scale; 1 px = 25.9 µm) |
