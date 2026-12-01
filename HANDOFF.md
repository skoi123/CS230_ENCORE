# ENCORE handoff: Tue Dec 1, morning

Final report due **Fri Dec 4, 11:59 PM PT** (≤5 pages excluding references, contributions and appendix;
NeurIPS template; no late days). Deliverable: report PDF plus code on Gradescope.
Plan of record: [reports/final_plan.md](reports/final_plan.md).

## Where things stand

All experiments are finished. **The test set has been scored once and is now closed.**

- **Validation grid:** 22 model families × 3 seeds = 66 fits on the artist-disjoint split
  (`results/encore_final_v1/metrics.jsonl`).
- **Artist-leakage runs:** the same models on a random re-split of the dev rows
  (`results/encore_random_v1/`).
- **Analysis tables and figures:** `final_report/analysis.json`, `final_report/figures/*.pdf`.
- **Test lock:** written before scoring, from validation only. Primary: residual fusion. Reference:
  metadata + stats MLP. 7 declared comparators. 27 checkpoint hashes. See `results/encore_final_v1/test_lock.json`.
- **Test receipt:** the predictions sha256 `4bc88ce2…` was recorded before labels were read.
  See `results/encore_final_v1/test_receipt.json`.

### Validation (MAE ↓, mean ± sd over 3 seeds)

| Model | Val MAE | Spearman |
|---|---|---|
| HitMusicNet-style (AE + MLP) | 9.239 ± .037 | 0.665 |
| Metadata MLP | 8.830 ± .009 | 0.699 |
| Metadata + stats MLP (**reference**) | 8.394 ± .020 | 0.727 |
| + MERT | 8.356 ± .024 | 0.731 |
| + MERT + lyrics, concat | 8.375 ± .033 | 0.727 |
| Metadata + MERT + lyrics, softmax gate | 8.275 ± .013 | 0.737 |
| **Residual fusion, stats context (primary)** | **8.202 ± .021** | 0.736 |
| Residual fusion, no adversary | 8.212 ± .013 | 0.735 |
| Residual, λ = 0.3 / λ = 1 | 8.235 / 8.293 | |
| Residual, no gate / fixed pooling / MSE loss / audio only | 8.212 / 8.207 / 8.225 / 8.249 | |
| MERT only | 11.126 | 0.446 |
| Pairwise within-artist loss | worse than pointwise (pair accuracy 0.529 vs 0.548) | |

### Test (11,356 tracks, 5,038 held-out artists; MAE ↓, mean ± sd over 3 seeds)

| Model | Test MAE | Spearman* | Δ vs reference [95% CI] | Δ, lowest follower quintile |
|---|---|---|---|---|
| Metadata MLP | 10.235 ± .033 | 0.601 | −1.30 [−2.43, −0.62] | −1.81 |
| HitMusicNet-style | 9.921 ± .040 | 0.664 | −1.00 [−1.43, −0.66] | −0.71 |
| Metadata + stats MLP (reference) | 8.994 ± .038 | 0.734 | — | — |
| + MERT | 8.959 ± .071 | 0.744 | +0.08 [−0.01, 0.17] | +0.35 [0.15, 0.56] |
| + MERT + lyrics, concat | 9.081 ± .043 | 0.732 | −0.07 [−0.26, 0.08] | +0.34 [0.11, 0.57] |
| **Residual fusion (primary)** | **8.910 ± .031** | 0.740 | **+0.09 [0.01, 0.17]** | **+0.34 [0.17, 0.51]** |
| Residual fusion, no adversary | 8.902 ± .021 | 0.742 | +0.08 [−0.03, 0.19] | +0.33 [0.14, 0.53] |

\*Spearman is computed on the 3-seed ensemble. Δ > 0 means lower MAE than the reference. CIs come from a paired
artist bootstrap with 2,000 resamples on seed 230.

### Takeaways for the write-up

1. **Residual fusion is the only model whose test improvement over the stats MLP is significant overall.**
   It is small: +0.09 MAE.
2. **The gain is concentrated on new and small artists.** In the lowest follower quintile, every
   content model improves by about 0.34 MAE with intervals that exclude zero. That is the cold-start result.
3. **The adversary does not help.** The no-adversary ablation matches it on validation and test. A probe
   recovers follower quintile at 30.9% with the adversary vs 31.6% without (chance 23%). Report it as a
   negative result. The gate already uses content more for small artists (mean gate 0.57 in Q1 vs 0.48 in Q5).
4. **Artist leakage is real.** A random split makes the metadata MLP look 0.50 MAE better but residual
   fusion only 0.29 better.
5. **Test is harder than validation for every model** (the metadata MLP goes from 8.83 to 10.24). Most of the
   gap is the top follower quintile (≈11.3 MAE for the content models, 13.8 for the metadata MLP), which points
   to a distribution shift across artist groups rather than overfitting to validation. The ranking of
   models is the same on both splits.
6. **Pairwise within-artist losses did not beat pointwise training.** This is also a negative result.

## Timeline

| When | What | Who |
|---|---|---|
| Tue Dec 1, afternoon | Fill `final_report/main.tex`: results tables, figures, discussion, limitations | Aliya + Claude |
| Tue Dec 1, evening | Full draft compiled (Overleaf or local) | Aliya |
| **Wed Dec 2** | **Sahil reviews the draft; both write Contributions bullets** | **Sahil**, Aliya |
| Thu Dec 3 | Revisions, page-limit trim, figure polish, code cleanup and README for Gradescope | both |
| Fri Dec 4, by evening | Submit report PDF + code (deadline 11:59 PM PT) | Aliya |

## What we need from you, Sahil

1. **Contributions bullets** for the report: what you did (AWS MERT extraction on T4, the dev cache,
   the earlier pipeline work, plus anything else).
2. **Review the draft on Wednesday**, especially Method, Experiments and Limitations.
3. **Authors:** confirm the author list. Enkhjin was on the proposal but not the milestone.
4. Nothing else is blocked on you. The dev MERT cache arrived and was verified (summary sha `ee425f50…`,
   all 4,059 shard hashes pass).

## Notes on what changed overnight

- `encore_train.py` reads MERT with direct file reads (≈3 GB/s, compared with 230 MB/s from memmap page faults). It also uses
  a pre-normalized fp16 cache (`data/encore_bundle/mert_norm_<key>.npy`, keyed by the training statistics and the
  raw file's size and mtime). Together these cut audio fits from 21 to about 2.5 min. Values differ from
  on-the-fly normalization only by fp16 rounding (max relative error 4.9e-4). Dev rows are bit-identical
  across the bundle rebuild.
- A resume bug was fixed (reloading `predictions.npz` duplicated its metadata keys).
- Test MERT was extracted on an Apple GPU (float16): 11,116 of 11,356 tracks succeeded. That is a 2.1% failure rate,
  compared with 0.4% on dev; missing audio is masked. T4 and MPS features agree to cosine ≈ 1.00000 on 48 calibration tracks.
- `scripts/overnight_chain.sh` runs, in order, the random split, the analysis and the bundle rebuild. It never locks or scores.
- Large artifacts (`data/`, `runs/`, checkpoints) stay out of Git. Small result JSONs are copied to `results/`.

## Reproduce (from the repo root)

```bash
.venv-baseline/bin/python scripts/encore_data.py --mert data/sahil_cache/mert-cache-v1 data/mert_test/test
.venv-baseline/bin/python scripts/encore_train.py --save-content --runs <families...>   # resumable
.venv-baseline/bin/python scripts/encore_train.py --split random --out encore_random_v1 \
  --runs metadata_reference summaries_mert_reference residual_summaries_full
.venv-baseline/bin/python scripts/encore_analysis.py
# Test was locked and scored on Tue Dec 1; final_evaluation.py refuses to score again.
```

AI use: the report includes a short disclosure (Claude helped with code and writing).
