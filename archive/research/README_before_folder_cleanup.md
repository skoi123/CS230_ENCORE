# ENCORE: song popularity from audio, lyrics and artist metadata

Stanford CS230 project — **Aliya Alsafa and Sahil Koita**.

**Course hand-in:** use `ENCORE_code_submission.zip` or the generated `submission/`
folder. The working repository also retains development history and local artifacts.

ENCORE predicts a song's recorded Spotify popularity, using artist metadata,
existing audio/lyric statistics, frozen MERT audio representations and multilingual
lyric embeddings. Training, validation and test artists are disjoint. The target
is a historical snapshot, not future streams or popularity at a fixed release age.

## Start here

```bash
# No dataset, model weights, GPU or third-party packages required:
python3 scripts/summarize_results.py
```

This checks the saved experiment membership, test lock/receipt and per-seed test
aggregations, then prints the final comparison. It does not independently
recompute predictions or prove the chronology of test access.

| Model | Validation MAE | Test MAE |
|---|---:|---:|
| Metadata MLP | 8.830 | 10.235 |
| Metadata + supplied audio/lyric statistics | 8.394 | 8.994 |
| Statistics baseline + MERT | 8.356 | 8.959 |
| Statistics baseline + MERT + semantic lyrics, concatenated | 8.375 | 9.081 |
| Residual fusion, validation-selected primary | 8.202 | 8.910 |
| Residual fusion without adversary | 8.212 | 8.902 |

MAEs average seeds 230/231/232. The primary seed 230 paired artist-bootstrap gain
is 0.088, 95% CI [0.010, 0.166]; it is a small improvement, about 1% of baseline error.
The statistics reference already includes content features. Joint residual fusion
does not guarantee a metadata-orthogonal residual, and follower adversarial
training shows no clear additional benefit. Low-follower held-out artists are not
necessarily newly established artists. Availability patterns may contribute to gains.

The final records are in [results/encore_final_v1/](results/encore_final_v1/).
The locked test has already been scored; cleanup does not retrain or reselect on it.

## Install and test

Python 3.9 or newer is required; Python 3.11 is a convenient fresh environment.
The dependency ranges below are compatible requirements, not an exact recreation
of every original training environment. Original baseline pins remain in
`requirements-baseline.txt`; extraction has separate dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_submission_tests.py
```

The submission tests use synthetic inputs and do not download data or models,
access AWS, or score the real test set. The full research repository also retains
historical AWS/extraction tests; those may need `requirements-extraction.txt`.

## Code map

| File | Role |
|---|---|
| `scripts/prepare_data.py` | Join SPD tables, deduplicate and assign artist/component splits |
| `scripts/baseline_utils.py`, `content_utils.py` | Training-only feature encoders and grouped bootstrap |
| `scripts/mert_models.py`, `multimodal_models.py` | Audio pooling and concatenated/gated heads |
| `scripts/residual_fusion_models.py` | Residual fusion, follower adversary and losses |
| `scripts/artist_pairs.py` | Matched within-artist objectives and ranking evaluation |
| `scripts/encore_data.py` | Assemble feature bundle; separate test labels |
| `scripts/encore_train.py` | Development training, early stopping and resume checks |
| `scripts/run_experiments.py` | Portable launcher for recorded grids |
| `scripts/final_evaluation.py` | Checkpoint locking and one-time held-out scoring |
| `scripts/encore_analysis.py` | Figures, diagnostics and follower probes from saved predictions |
| `scripts/summarize_results.py` | Data-free inspection of published results |
| `scripts/make_submission.py` | Allowlisted, checksum-manifested code ZIP |

Only prediction heads, projections, pooling, gates and adversaries are trained.
MERT and the multilingual lyric transformer remain frozen. Reference MLPs use
128/64 hidden units, ReLU and dropout. Residual fusion adds a gated content
correction to its jointly trained metadata/statistics branch.

## Reproduce training with private artifacts

The dataset, audio, embeddings, model checkpoints and per-track predictions are
**not in the code ZIP or GitHub**. See [docs/SUBMISSION.md](docs/SUBMISSION.md) for
required paths, extraction commands, model revisions and reproduction limits.
In particular, published test numbers cannot be independently reproduced from
aggregate JSON alone. Existing previews may have disappeared since extraction.

If `data/encore_bundle/` and its required encoders are already available:

```bash
# Single development fit; use a fresh output directory:
python scripts/encore_train.py --device cpu --out encore_reproduction_v1 \
  --runs summaries_reference residual_summaries_full --seeds 230

# Preview the complete22-family, 3-seed study without training:
python scripts/run_experiments.py --dry-run

# Run the recorded grid; use --device mps or cuda when available:
python scripts/run_experiments.py --device cpu --out encore_reproduction_grid_v1

# Rebuild figures from private saved predictions, leaving report figures intact:
python scripts/encore_analysis.py --out encore_reproduction_grid_v1 \
  --output-dir output/reproduction_report
```

CPU fitting is supported but can be slow. The original final fits used Apple MPS;
GPU/CPU/library differences can change results. Test-locked run folders are
read-only to the trainer. The separate scorer checks checkpoint hashes, verifies
validation prediction agreement and saves test predictions before opening the
separate test-label file; it refuses to overwrite completed test metrics.

## Report and submission

The editable report is [final_report/main.tex](final_report/main.tex). The reading
PDF is `final_report/ENCORE_final_report_draft.pdf` when generated locally. Compile:

```bash
cd final_report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Build the lean code package from the repository root:

```bash
python3 scripts/make_submission.py
```

Output: `ENCORE_code_submission.zip`. This is a code-only package: final training,
evaluation and feature-extraction scripts, focused tests, pinned model/experiment
configuration, requirements and a short README. It omits the report, plots, bulk
results, notebooks, old experiment sweeps, cloud utilities, raw data and weights.
The generated `submission/` folder has the same contents for easy inspection.
Report files are submitted separately. Research history is preserved in this repo.

Dataset: [SpotGenTrack Popularity Dataset, version 1](https://data.mendeley.com/datasets/4m2x4zngny/1).
Pretrained models: [MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M) and
[multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).
Code and writing were developed with assistance from ChatGPT/Codex and Claude.
