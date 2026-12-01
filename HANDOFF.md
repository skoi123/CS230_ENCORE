# ENCORE handoff — Mon Nov 30, evening

## Paused state (Mon Nov 30, 8:45 PM PT): pick up here

- **Sahil's dev MERT cache: received and verified.** Summary sha256 `ee425f50…` matches
  the recorded value, all 4,059 shards pass their hashes, and coverage is 53,380 / 11,282.
  The bundle is built in `data/encore_bundle/`. T4 vs. Apple-GPU features agree to cosine ≈ 1.00000
  (median relative error 0.03%) on 48 calibration tracks.
- **Test MERT:** 5,536 / 11,356 songs done; resumes from its shards.
- **Validation grid:** 6 fits done in `runs/encore_final_v1/` (metadata MLP 8.830, metadata + stats
  8.394, both 3-seed means). The pilot fit before the chunked-read fix is kept in
  `runs/encore_pilot_fullshuffle/` (metadata + stats + MERT: 8.341).
- **To resume both jobs:** `scripts/resume_all.sh` (plugged in, Low Power Mode off).
- After that: random-split runs → `encore_analysis.py` → show the validation table → lock →
  score test once → fill `final_report/main.tex`.

Final report due **Fri Dec 4, 11:59 PM PT** (≤5 pages, course template). Deliverable: report + code.
Plan of record: [reports/final_plan.md](reports/final_plan.md).

## Done since the milestone

| Item | Result |
|---|---|
| Cohort rebuilt from public SPD on Aliya's Mac | All 5 source hashes match; split manifest sha256 `144941b6…` is **bit-identical** to every recorded run |
| Metadata / content baselines refitted | Metadata MLP val MAE **8.832** (recorded 8.833); metadata + stats **8.428** (recorded 8.424) |
| Lyric quality rules | Recomputed for train/val/test; dev counts match `reports/semantic_lyrics_audit/summary.json` exactly |
| Semantic lyric embeddings (all splits, incl. test) | `scripts/extract_lyrics_local.py`, pinned MiniLM revision; replaces the AWS job that never finished |
| **Test-split MERT features** | Never extracted before. Running locally (Apple GPU, float16): `scripts/run_mert_extractions.sh` |
| New code (smoke-tested on synthetic data) | `encore_data.py`, `encore_train.py`, `hitmusicnet.py`, `final_evaluation.py`, `encore_analysis.py`, `tests/test_encore_train.py` |
| Report scaffold | `final_report/main.tex` — all sections; red `[ ]` = numbers still to fill |

## What we need from you, Sahil

**The development MERT cache:** everything under
`s3://encore-mert-benchmark-461905260955-us-west-2/encore-benchmark/inputs/mert-cache-v1/`
(4,059 `shard-*.npz` + `extraction_summary.json`, ~8–9 GB). A presigned URL to a
tarball or a Drive/Box folder both work. Until it arrives, Aliya's Mac re-extracts
the dev set locally as a fallback (~15 h).

Also, please write your bullets for the **Contributions** section of the report.

## What happens once the cache arrives (all commands from the repo root)

```bash
# 1. Assemble features for all splits (dev cache from T4 + local test cache)
.venv-baseline/bin/python scripts/encore_data.py --mert <path-to>/mert-cache-v1 data/mert_test/test

# 2. Validation grid, 3 seeds each (resumable; skips finished runs)
.venv-baseline/bin/python scripts/encore_train.py --save-content --runs \
  metadata_reference summaries_reference hitmusicnet mert_only \
  metadata_mert_reference summaries_mert_reference metadata_lyrics \
  metadata_multimodal_concat metadata_multimodal_gated summaries_multimodal_concat \
  residual_summaries_full residual_summaries_full@lam=0.3 residual_summaries_full@lam=1 \
  residual_summaries_noadv residual_summaries_nogate residual_summaries_audio_full \
  residual_summaries_full@pool=fixed residual_summaries_full@loss=mse residual_metadata_full \
  pair_pointwise pair_pairwise pair_joint

# 3. Artist-leakage gap: same models on a random re-split of dev rows
.venv-baseline/bin/python scripts/encore_train.py --split random --out encore_random_v1 \
  --runs metadata_reference summaries_mert_reference residual_summaries_full

# 4. Tables + figures -> final_report/analysis.json, final_report/figures/
.venv-baseline/bin/python scripts/encore_analysis.py

# 5. Lock the choice made on validation, then score test ONCE (refuses to re-run)
.venv-baseline/bin/python scripts/final_evaluation.py --lock --runs <reference> <final> ... --rationale "..."
.venv-baseline/bin/python scripts/final_evaluation.py --score
```

`encore_train.py --device cuda` works on a GPU box too, if that's faster for you.
It needs `data/encore_bundle/` (features.npz + mert.npy, ~9 GB) and `runs/*_baselines_v1/models/`.

## Things to know

- **Two extraction devices.** Dev MERT came from your T4 (float16 autocast); test MERT
  comes from an Apple GPU (float16 autocast). Float16 vs float32 on the same Mac agrees
  to cosine 0.999998 over 48 training clips. Once your cache arrives, we'll compare it against
  48 training tracks extracted locally (`data/mert_test/calibration_fp16/`) to bound any cross-device difference.
- **Test labels** are written to a separate file (`data/encore_bundle/test_labels.npz`) that
  only `final_evaluation.py --score` opens, after it hashes the test predictions.
- **Not committed yet.** Nothing from this session is in Git. Large artifacts stay out of Git, as before.
- **AI use.** The report includes a short AI-use disclosure (Claude helped with code and writing).
