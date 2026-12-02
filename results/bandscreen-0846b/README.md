# Band screen known answer that failed at the fit: PHerc0846B (awarded First Letters 2026-11; not prize-eligible)
Band z 4250–5750 of volume 20250804142305 (9.362 µm, 113 keV), archived villa `fit_spiral` fit (pre-2026-11 refactor), 120
windings snapped onto the public m7 surface prediction, 97 kept, re-gridded, Studio soft-loss maps at stride 96 (order S;
5 off-surface null maps), 37.5 mm tiles, three fresh Claude Opus 5.5 reviewers with `bandscreen/brief_template.md`.

The award reference is the winner's grown mesh (github brkzak/Pherc0846B_submission, `input/`), nodes rows 105:180,
cols 73:287 (the read lines). No kept winding follows it: the best single winding (w026) holds 13.1% of the reference nodes
within 15 voxels, so the award-tile rule is invalid for this band and the review's 0 hits do not test the screen's
sensitivity. 63% of the reference nodes are within 15 voxels of some kept winding, but the nearest winding changes across
the region (`award_blocks.txt`): the fit crosses the award sheet instead of following it.

| file | content |
|---|---|
| `award_tiles_all97.json` | `award_tiles.py` on all 97 kept windings (header-only key, before the review): valid false |
| `award_blocks.txt` | `award_blocks.py`: nearest winding / median distance per 15-row x 20-col block of the reference |
| `key.tsv`, `grades_R1.tsv` … `grades_R3.tsv`, `screen_score.txt` | key, three blind reviews, scoring (0 hits; nulls 0/0/0) |
| `keep.txt`, `frame.jsonl` | keep list; `frame_sign.py` output |
