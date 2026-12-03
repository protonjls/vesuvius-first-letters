# results/refbench-0211: clean-checkout runs of refbench/

Two runs of the same clean checkout (commit 6b0acf9, `git status` empty), 2026-12-03, scripts unmodified, each running
`refbench/tests/test_refbench.py`, `refbench/demo_0211.sh` and `refbench/refine_demo.sh`:

| run | hardware | tests | demo_0211.sh | refine_demo.sh |
|---|---|---|---|---|
| `gpu/` | 4 CPU cores + an H100 MIG 1g.10gb slice (torch picks CUDA; bf16 autocast, as the model's original run) | ok, 9 s | PASS, 72 s | PASS, 142 s incl. CT download (refine 3 iterations ≈ 42 s); re-run vs shipped `m4_s20`: median \|d\| 0.0000 |
| `cpu/` | 8 CPU cores, no GPU (fp32) | ok, 12 s | PASS, 88 s | PASS, 760 s (refine ≈ 610 s); re-run vs shipped `m4_s20`: median \|d\| 0.0081, p90 0.0284 |

Scores in both runs (median |d| to v9, voxels): `init_w034` award crop 1.6423, devL 1.411, devTB 1.609; `m4_s20` award crop
1.6674, devL 0.872, devTB 0.906; the CPU re-run of `lor.py refine` scores 1.6697 / 0.872. Shift known answer: v9 moved
+0.5 / +1.0 / −2.0 voxels reads back 0.4995 / 0.9989 / 1.9979.

Files per run: `env.txt`, `commit.txt`, `status.txt`, `tests.log`, `demo.log`, `refine.log`; `demo/` (`kat.json`,
`award_*.json`, `dev_eval.json`, `score.json`, `award_map.json`, `demo_summary.txt`, sha256 lists of the downloaded v9 and of
the shipped data); `refine/` (`refine_log.json` of the re-run, `rerun_vs_shipped.json`, `award_rerun.json`,
`dev_eval_rerun.json`, `refine_summary.txt`). `gpu/demo/award_map.png`: signed distance to v9 over the award crop, top row
`init_w034`, bottom row `m4_s20` (pink d > 0, violet d < 0, grey 0, clipped at ±5 voxels). The downloaded v9 mesh, the CT
box and the re-run meshes are not included. Local paths are replaced by `<clean-checkout>` and `<out>`.
