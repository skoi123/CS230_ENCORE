# ENCORE — CS230 project

**Aliya Alsafa and Sahil Koita**

ENCORE predicts the Spotify popularity score (0–100) for songs by **artists never seen in
training**. It combines frozen MERT audio representations and multilingual Sentence-BERT lyric
embeddings with artist metadata in a gated residual fusion model, ŷ = f_m(m) + g(m)·f_c(h).

## Final results

These results use the artist-disjoint SpotGenTrack split: 53,626 train / 11,316 validation /
11,356 test tracks. Models were locked on validation, and the test set was scored once. Values are
mean MAE over 3 seeds. Δ is the gain over the stats MLP, with a 95% paired artist-bootstrap interval.

| Model | Val MAE | Test MAE | Test Δ [95% CI] | Test Δ, lowest follower quintile |
|---|---|---|---|---|
| Metadata MLP | 8.830 | 10.235 | −1.30 [−2.43, −0.62] | −1.81 |
| HitMusicNet-style (AE + MLP) | 9.239 | 9.921 | −1.00 [−1.43, −0.66] | −0.71 |
| Stats MLP (metadata + supplied statistics; reference) | 8.394 | 8.994 | — | — |
| + MERT (concat) | 8.356 | 8.959 | +0.08 [−0.01, 0.17] | +0.35 |
| + MERT + lyrics (concat) | 8.375 | 9.081 | −0.07 [−0.26, 0.08] | +0.34 |
| **Gated residual fusion (ours)** | **8.202** | **8.910** | **+0.09 [0.01, 0.17]** | **+0.34 [0.17, 0.51]** |
| Residual fusion, no adversary | 8.212 | 8.902 | +0.08 [−0.03, 0.19] | +0.33 |

The full grid, ablations, artist-leakage gap and error analysis are in the report. Exact numbers
are in `results/encore_final_v1/` and `final_report/analysis.json`.

## Files to submit

- **Code:** [deliverables/ENCORE_code_submission.zip](deliverables/ENCORE_code_submission.zip)
- **Report reading draft:** [deliverables/ENCORE_final_report_draft.pdf](deliverables/ENCORE_final_report_draft.pdf)

The code ZIP contains the final pipeline, feature extraction, configs, requirements
and focused tests. The report is separate. The [course instructions](https://cs230.stanford.edu/project/)
require organized code; data and additional libraries do not need to be included.

## Current workspace

| Folder | Purpose |
|---|---|
| `scripts/` | Final data, feature-extraction, training and evaluation code |
| `tests/` | Focused synthetic tests |
| `configs/` | Experiment grid, pinned model hashes and fixed analysis inputs |
| `final_report/` | Editable LaTeX report, figures and compiled PDF |
| `deliverables/` | Code ZIP and report PDF to review/upload |
| `tools/` | Submission builder, result summary and detailed run instructions |
| `results/` | Final experiment and random-split result records |
| `SpotGenTrack/`, `data/`, `runs/` | Local dataset, feature caches and experiment artifacts |
| `archive/` | Earlier experiments, notes, notebooks and temporary outputs |

Data/cache folders retain their original paths so the pipeline still works.
Archived files were moved, not deleted. See `archive/folder_cleanup_plan.json`
for the source/destination map. `archive/local/` is excluded from Git.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Full fitting needs the separate dataset and feature caches. The self-contained
[code instructions](tools/submission_readme.md) explain preprocessing, extraction,
training, cache handoff and independent evaluation. GitHub does not contain the
private prepared bundle; request it from a project owner. Bundle assembly refuses
overwrites unless explicitly requested and retains the previous bundle as a backup.
The tests use artificial data and do not score the real test set.

## Reproduce

These commands need the prepared feature bundle (`features.npz`, `mert.npy`,
`manifest.json`) in `data/encore_bundle/`. Request it from a project owner, or
rebuild it from the raw dataset with the extraction steps in
[tools/submission_readme.md](tools/submission_readme.md).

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

Rebuilding the bundle from raw data runs, in order: `prepare_data.py`,
`fit_preprocessing.py`, lyric and MERT extraction (`extract_lyrics_local.py`,
`extract_audio.py`), then `encore_data.py`. The full commands are in
[tools/submission_readme.md](tools/submission_readme.md).

The learning-curve plot uses a saved historical training-size experiment;
`configs/learning_curve_provenance.json` identifies its archived generators and
protocol. It is separate from the final experiment grid. The development-only
constant baseline can be reproduced with `python scripts/constant_baseline.py`.

Inspect saved aggregate results without the dataset or third-party packages:

```bash
python3 tools/summarize_results.py
```

Rebuild and verify the code ZIP:

```bash
python3 tools/make_submission.py
python3 tools/make_submission.py --verify deliverables/ENCORE_code_submission.zip
```

The final model configurations and saved test results were preserved by this
folder cleanup. The locked test has already been evaluated; reproductions use a
fresh run directory.
