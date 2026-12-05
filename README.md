# ENCORE: Estimating New-Artist Popularity from Content with Residual Fusion

**Aliya Alsafa and Sahil Koita**, Stanford CS230, Autumn 2026

ENCORE predicts the Spotify popularity score (0–100) for songs by **artists never seen in
training**. It combines frozen MERT audio representations and multilingual Sentence-BERT lyric
embeddings with artist metadata in a gated residual fusion model, ŷ = f_m(m) + g(m)·f_c(h).

## Deliverables

| Deliverable | File |
|---|---|
| Final report (PDF) | [deliverables/ENCORE_final_report.pdf](deliverables/ENCORE_final_report.pdf) |
| Code submission (ZIP, 36 files) | [deliverables/ENCORE_code_submission.zip](deliverables/ENCORE_code_submission.zip) |
| Poster (30 × 20 in PDF) | [deliverables/ENCORE_poster.pdf](deliverables/ENCORE_poster.pdf) |
| Report source (LaTeX) | [final_report/main.tex](final_report/main.tex), figures in [final_report/figures/](final_report/figures/) |
| Poster source (LaTeX) | [poster/poster.tex](poster/poster.tex) |

## Final results

These results use the artist-disjoint SpotGenTrack split: 53,626 train / 11,316 validation /
11,356 test tracks. No artist appears in more than one split. Models were locked on validation,
and the test set was scored once. MAE values are means over 3 seeds. Δ is the gain over the stats
MLP for the seed-230 models, with a 95% paired artist-bootstrap interval.

| Model | Val MAE | Test MAE | Test Δ [95% CI] | Test Δ, lowest follower quintile |
|---|---|---|---|---|
| Metadata MLP | 8.830 | 10.235 | −1.30 [−2.43, −0.62] | −1.81 |
| HitMusicNet-style (AE + MLP) | 9.239 | 9.921 | −1.00 [−1.43, −0.66] | −0.71 |
| Stats MLP (metadata + supplied statistics; reference) | 8.394 | 8.994 | — | — |
| + MERT (concat) | 8.356 | 8.959 | +0.08 [−0.01, 0.17] | +0.35 |
| + MERT + lyrics (concat) | 8.375 | 9.081 | −0.07 [−0.26, 0.08] | +0.34 |
| **Gated residual fusion (ours)** | **8.202** | **8.910** | **+0.09 [0.01, 0.17]** | **+0.34 [0.17, 0.51]** |
| Residual fusion, no adversary | 8.212 | 8.902 | +0.08 [−0.03, 0.19] | +0.33 |

## Audit guide

### Check the saved results in under a minute

None of these commands need the dataset.

```bash
python3 tools/summarize_results.py
```
This checks the test lock/receipt hashes and the inventory of 66 development fits and
27 locked checkpoints. It then prints the validation/test table above. It needs only the
Python standard library.

```bash
python3 tools/make_submission.py --verify deliverables/ENCORE_code_submission.zip
```
This checks the ZIP's file list and SHA-256 checksums against its manifest and scans it for credentials.
The ZIP is built from an explicit allowlist of repository files (`tools/make_submission.py`).

```bash
python -m unittest discover -s tests -v
```
This runs 26 tests on small synthetic data, after the `pip install` below. They cover
leakage and deduplication checks, the baselines, residual fusion, bundle provenance and
an end-to-end training smoke test.

### Where each report result comes from

| Report item | Evidence | Produced by |
|---|---|---|
| Cohort, split and features (§3) | `configs/`, split manifest hash in Appendix D | `scripts/prepare_data.py`, `fit_preprocessing.py`, `encore_data.py` |
| Model (§4, Fig. 1) | `scripts/residual_fusion_models.py` | trained by `scripts/encore_train.py` |
| Baselines (§4) | `scripts/baseline_utils.py`, `hitmusicnet.py`, `multimodal_models.py`, `mert_models.py`, `constant_baseline.py` | `scripts/encore_train.py` |
| Validation results and ablations (Table 1, Table 3) | [results/encore_final_v1/metrics.jsonl](results/encore_final_v1/metrics.jsonl), [final_report/analysis.json](final_report/analysis.json) | `scripts/run_experiments.py`, then `scripts/encore_analysis.py` |
| Quintile MAE, gates, probe (Fig. 2, §5) | `final_report/analysis.json`, `final_report/figures/` | `scripts/encore_analysis.py` |
| Within-artist pairs (Appendix C) | `scripts/artist_pairs.py`; `pair_*` runs in `metrics.jsonl` | `scripts/encore_train.py` |
| Artist-leakage gap (§5) | [results/encore_random_v1/](results/encore_random_v1/) | `scripts/encore_analysis.py --random-out` |
| Held-out test results (Table 2, §5.1) | [results/encore_final_v1/test_metrics.json](results/encore_final_v1/test_metrics.json), `test_lock.json`, `test_receipt.json` | `scripts/final_evaluation.py --lock`, then `--score` |
| Post-hoc "Various Artists" exclusion (§6) | [results/encore_final_v1/test_posthoc_various_artists.json](results/encore_final_v1/test_posthoc_various_artists.json) | `scripts/posthoc_various_artists.py` |
| Learning curve (Appendix A) | `configs/learning_curve.csv`, `configs/learning_curve_provenance.json` | archived historical experiment (see below) |

[results/README.md](results/README.md) describes every saved result file. It also explains how the
test set was protected. Model choices were locked with checkpoint hashes before the test labels
were opened, the predictions were hashed before scoring, and the scoring script refuses to run twice.

## Repository layout

| Folder | Contents |
|---|---|
| `scripts/` | The final pipeline: data preparation, feature extraction, models, training, test evaluation, analysis |
| `tests/` | Synthetic-data tests (no dataset needed) |
| `configs/` | Experiment grid, pinned encoder revisions and hashes, lyric-audit rules, learning-curve inputs |
| `results/` | Saved aggregate results of the final and random-split experiments ([README](results/README.md)) |
| `final_report/` | Report LaTeX source, bibliography, figures, `analysis.json` and compiled PDF |
| `poster/` | Poster LaTeX source and PDF ([README](poster/README.md)) |
| `deliverables/` | The files we submitted: report PDF, code ZIP and poster PDF |
| `tools/` | Result checker, code-ZIP builder and the full code instructions ([submission_readme.md](tools/submission_readme.md)) |
| `archive/` | Earlier development work: milestone, notebooks, exploratory scripts and reports ([README](archive/README.md)). It is not needed to reproduce the final results. |

These are **not in Git** and are listed in `.gitignore`:
- the dataset (`SpotGenTrack/`)
- feature caches (`data/`)
- model checkpoints and predictions (`runs/`)

They are large, or derived from the dataset (CC BY 4.0, [Mendeley Data](https://doi.org/10.17632/4m2x4zngny.1)).

## Reproduce

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Run

Training needs the prepared feature bundle (`features.npz`, `mert.npy`, `manifest.json`) in
`data/encore_bundle/`. Request it from a project owner, or rebuild it from the raw dataset with
the extraction steps in [tools/submission_readme.md](tools/submission_readme.md).

```bash
# Train the reference and primary model (one seed); use --device mps or cuda if available
python scripts/encore_train.py --device cpu --out reproduction \
  --runs summaries_reference residual_summaries_full --seeds 230
python scripts/constant_baseline.py

# Full recorded grid (22 families, 3 seeds); remove --dry-run to train
python scripts/run_experiments.py --device cpu --out reproduction_grid --dry-run

# Lock model choices, then score the held-out test set once
python scripts/final_evaluation.py --out reproduction --lock \
  --runs summaries_reference residual_summaries_full --seeds 230 \
  --reference summaries_reference --primary residual_summaries_full \
  --rationale "Independent reproduction; model choices fixed before test scoring"
python scripts/final_evaluation.py --out reproduction --score --device cpu

# Analysis tables and figures
python scripts/encore_analysis.py --out reproduction_grid \
  --output-dir runs/reproduction_grid/analysis --skip-tsne
```

Rebuilding the bundle from raw data runs these scripts in order:
1. `prepare_data.py`
2. `fit_preprocessing.py`
3. lyric and MERT extraction: `extract_lyrics_local.py`, `extract_audio.py`
4. `encore_data.py`

The full commands are in [tools/submission_readme.md](tools/submission_readme.md). The
locked test in `results/encore_final_v1/` has already been scored once, so reproductions
use a fresh run directory.

The learning-curve figure uses a saved historical training-size experiment, separate from
the final grid. `configs/learning_curve_provenance.json` lists its archived generators and
file hashes.

To rebuild the code ZIP:

```bash
python3 tools/make_submission.py
```

## Contributions and AI use

See the Contributions and AI Disclosure sections of the
[final report](deliverables/ENCORE_final_report.pdf), page 6.
