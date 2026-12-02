# ENCORE: Estimating New-Artist Popularity from Content with Residual Fusion

Stanford CS230 final project (Fall 2026), by Aliya Alsafa and Sahil Koita.
Report: [`final_report/main.tex`](final_report/main.tex).

ENCORE predicts the Spotify popularity score (0–100) of songs by **artists never seen in
training**. It uses a song's 30-second preview audio (frozen MERT-v1-95M), its lyrics (frozen
multilingual Sentence-BERT) and artist metadata. In the proposed **gated residual fusion** model,
content only corrects a metadata prediction, ŷ = f_m(m) + g(m)·f_c(h). A gradient-reversal
adversary discourages the content representation h from encoding artist follower count.

## Final results

All results use the artist-disjoint split of SpotGenTrack: 76,298 single-artist tracks from
33,591 artists, divided into 53,626 train / 11,316 validation / 11,356 test tracks. Models were
selected on validation and locked, and the test set was scored once. Values are mean MAE over
3 seeds; Δ is the gain over the stats MLP with a 95% paired artist-bootstrap interval.

| Model | Val MAE | Test MAE | Test Δ [95% CI] | Test Δ, lowest follower quintile |
|---|---|---|---|---|
| Metadata MLP | 8.830 | 10.235 | −1.30 [−2.43, −0.62] | −1.81 |
| HitMusicNet-style (AE + MLP) | 9.239 | 9.921 | −1.00 [−1.43, −0.66] | −0.71 |
| Stats MLP (metadata + supplied statistics; reference) | 8.394 | 8.994 | — | — |
| + MERT (concat) | 8.356 | 8.959 | +0.08 [−0.01, 0.17] | +0.35 |
| + MERT + lyrics (concat) | 8.375 | 9.081 | −0.07 [−0.26, 0.08] | +0.34 |
| **Gated residual fusion (ours)** | **8.202** | **8.910** | **+0.09 [0.01, 0.17]** | **+0.34 [0.17, 0.51]** |
| Residual fusion, no adversary | 8.212 | 8.902 | +0.08 [−0.03, 0.19] | +0.33 |

The full validation grid (22 model families × 3 seeds), ablations, the artist-leakage gap and the
error analysis are in the report. Exact numbers are in [`results/encore_final_v1/`](results/encore_final_v1/)
and [`final_report/analysis.json`](final_report/analysis.json).

## Repository map

| Path | What it is |
|---|---|
| `scripts/prepare_data.py`, `scripts/audit_data.py` | Build the single-artist cohort and the artist-disjoint split (frozen, hash-guarded) |
| `scripts/train_metadata_baselines.py`, `scripts/train_content_baselines.py` | Fit the training-only feature encoders and the original baselines |
| `scripts/audit_semantic_lyrics.py`, `scripts/extract_lyrics_local.py` | Lyric quality audit and multilingual SBERT lyric embeddings |
| `scripts/build_test_mert_manifest.py`, `scripts/aws/mert_stream_worker.py`, `scripts/run_mert_extractions.sh` | Frozen MERT feature extraction (CUDA or Apple MPS, float16), resumable and hash-verified |
| `scripts/encore_data.py` | Assemble the feature bundle (metadata, statistics, lyrics, MERT); test labels go to a separate file |
| `scripts/residual_fusion_models.py`, `scripts/mert_models.py`, `scripts/multimodal_models.py`, `scripts/hitmusicnet.py` | Model definitions (residual fusion + GRL adversary, MERT pooling, concat/gated fusion, HitMusicNet-style baseline) |
| `scripts/encore_train.py` | Main trainer for every model family, artist or random split, resumable |
| `scripts/encore_analysis.py` | Validation tables, bootstraps, probes, leakage gap and report figures |
| `scripts/final_evaluation.py` | Locks the validation-chosen models, then scores the test set exactly once |
| `tests/` | Unit and smoke tests (`tests/test_encore_train.py` runs the whole pipeline on synthetic data) |
| `results/` | Small aggregate outputs kept in Git (metrics, test lock, receipt, test metrics) |
| `final_report/` | LaTeX report, figures, bibliography |
| `docs/` | Reproducibility notes, experiment log, earlier README snapshot |

Large artifacts (`SpotGenTrack/`, `data/`, `runs/`, checkpoints, feature caches) are not in Git.

## Setup

Python 3.13. Two virtual environments are used: one for training and analysis, one for MERT extraction.

```bash
python3.13 -m venv .venv-baseline
.venv-baseline/bin/pip install -r requirements-baseline.txt -r requirements-optional.txt
python3.13 -m venv .venv-extract
.venv-extract/bin/pip install torch==2.8.0 transformers==4.38.2 soundfile==0.13.1 numpy==1.26.4 pandas==3.0.6
```

Download [SpotGenTrack (SPD v1)](https://data.mendeley.com/datasets/4m2x4zngny/1) into
`SpotGenTrack/` without modifying the files. The expected layout and source hashes are in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Reproduce

Run everything from the repo root, in this order.

```bash
# 1. Cohort, split and training-only encoders
.venv-baseline/bin/python scripts/audit_data.py
.venv-baseline/bin/python scripts/prepare_data.py
.venv-baseline/bin/python scripts/train_metadata_baselines.py
.venv-baseline/bin/python scripts/train_content_baselines.py

# 2. Content features: lyrics (MPS or CUDA), then MERT (about 1 h on a T4; several hours on an Apple M3)
.venv-extract/bin/python scripts/extract_lyrics_local.py --device mps
.venv-baseline/bin/python scripts/build_test_mert_manifest.py
scripts/run_mert_extractions.sh development test

# 3. Feature bundle
.venv-baseline/bin/python scripts/encore_data.py --mert data/mert_dev data/mert_test/test

# 4. Validation grid (resumable) and the random-split leakage runs
.venv-baseline/bin/python scripts/encore_train.py --save-content --runs \
  metadata_reference summaries_reference hitmusicnet mert_only metadata_mert_reference \
  summaries_mert_reference metadata_lyrics metadata_multimodal_concat metadata_multimodal_gated \
  summaries_multimodal_concat residual_summaries_full residual_summaries_full@lam=0.3 \
  residual_summaries_full@lam=1 residual_summaries_noadv residual_summaries_nogate \
  residual_summaries_audio_full residual_summaries_full@pool=fixed residual_summaries_full@loss=mse \
  residual_metadata_full pair_pointwise pair_pairwise pair_joint
.venv-baseline/bin/python scripts/encore_train.py --split random --out encore_random_v1 \
  --runs metadata_reference summaries_mert_reference residual_summaries_full

# 5. Analysis and figures
.venv-baseline/bin/python scripts/encore_analysis.py

# 6. Lock the models chosen on validation, then score the test set once
.venv-baseline/bin/python scripts/final_evaluation.py --lock --reference summaries_reference \
  --primary residual_summaries_full --runs summaries_reference residual_summaries_full ... --rationale "..."
.venv-baseline/bin/python scripts/final_evaluation.py --score
```

Our development MERT features were extracted on an NVIDIA T4 (AWS) and the test features on an
Apple M3 GPU, both float16. On 48 training clips extracted on both, the cosine similarity is above
0.99999. The full validation grid took about 5 hours on an Apple M3 (16 GB). Each audio model took about
2.5–7 minutes per fit.

## Tests

```bash
.venv-baseline/bin/python -m unittest discover -s tests
```

## Evaluation safeguards

- **Artist-disjoint split:** no artist appears in more than one partition. Preprocessing and
  normalization are fitted on training rows only.
- **Separate test labels:** they live in their own file. Only `final_evaluation.py --score` opens it,
  after writing the SHA-256 of the test predictions (`results/encore_final_v1/test_receipt.json`).
- **Hashed lock:** `test_lock.json` records which models and checkpoints were chosen before scoring,
  with their hashes. The scorer refuses to run twice.
- **Post-hoc analysis is labeled:** for example, `results/encore_final_v1/test_posthoc_various_artists.json`
  is marked as post-hoc and was not used for model selection.

## Use of AI tools

We used Claude (Anthropic) as a coding and writing assistant. The research question, model design,
experimental choices and conclusions are our own.
