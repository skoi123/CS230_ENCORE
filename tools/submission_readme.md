# ENCORE — CS230 code submission

Aliya Alsafa and Sahil Koita

Predict a song's recorded Spotify popularity using artist metadata, basic song
statistics, frozen MERT audio features and multilingual lyric embeddings. The
main model adds a gated content correction to a metadata/statistics prediction.
Training, validation and test artists are disjoint.

## Setup and tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Python 3.9+ is supported; our smoke tests use PyTorch 2.8. The tests use synthetic
inputs and do not download data or score the real test set.

## Run with the prepared feature bundle

Ask a project owner for the prepared bundle: `features.npz`, `mert.npy`, and
`manifest.json`. Put these files in `data/encore_bundle/`. For independent,
explicitly locked test scoring, also request `test_labels.npz` separately.
GitHub access alone does not provide these private files; no public cache link
is included. Request an owner-provided transfer and compare the files against
the SHA-256 values in the accompanying manifest where present. The original
manifest may lack an audio-file hash; request that checksum with the transfer.
Data, embeddings and model weights are separate from this code submission.

```bash
python scripts/encore_train.py --device cpu --out reproduction \
  --runs summaries_reference residual_summaries_full --seeds 230
python scripts/constant_baseline.py

# Full recorded grid (22 families, 3 seeds); --dry-run prints the command only:
python scripts/run_experiments.py --device cpu --out reproduction_grid --dry-run
```

Remove `--dry-run` to actually train the full grid. Each run writes
`runs/<out>/metrics.jsonl`, `predictions.npz`, `config.json` and one `.pt`
checkpoint per model/seed. `--save-content` (enabled in the grid config) also
saves content diagnostics for the representation analyses. The median baseline
prints training and validation metrics and never opens test labels.

Use `--device mps` or `cuda` when available. CPU training can be slow. Test-locked
run folders cannot be retrained. The test set was already scored; reproduce
training in a fresh output folder. `final_evaluation.py` contains the checkpoint
lock and one-time test-scoring protocol, exercised only on artificial data by tests.

## Prepare data and extract features from scratch

Obtain [SpotGenTrack, version 1](https://data.mendeley.com/datasets/4m2x4zngny/1).
Place `spotify_tracks.csv`, `spotify_artists.csv` and `spotify_albums.csv` under
`SpotGenTrack/Data Sources/`, and `low_level_audio_features.csv` and
`lyrics_features.csv` under `SpotGenTrack/Features Extracted/`.
Run in a fresh workspace to preserve the original processed artifacts:

```bash
python scripts/prepare_data.py
python scripts/fit_preprocessing.py
python -m pip install -r requirements-extraction.txt
python scripts/download_lyric_model.py
python scripts/extract_lyrics_local.py --device cpu
python scripts/download_mert_model.py
python scripts/build_test_mert_manifest.py
python scripts/extract_audio.py \
  --manifest data/mert_test/development_manifest.json \
  --output data/mert_development --model-dir data/external/mert_pilot \
  --device cpu --max-seconds 3600
```

The MERT extractor resumes verified shards; repeat a timed-out run until complete.
Extract test inputs with the same frozen encoder; this does not score test labels:

```bash
python scripts/extract_audio.py \
  --manifest data/mert_test/test_manifest.json \
  --output data/mert_test/test --model-dir data/external/mert_pilot \
  --device cpu --max-seconds 3600
```

Repeat until both extraction summaries say `completed`, then assemble the bundle:

```bash
python scripts/encore_data.py --mert data/mert_development data/mert_test/test
```

Assembly checks the split/model provenance, shard hashes, row alignment and
modality shapes. Every track must have an extraction record, including failures.
It writes `features.npz`, `mert.npy`, `test_labels.npz` and `manifest.json` only
after a successful staged build. Existing destinations are refused by default.
Use `--output data/another_bundle` for a separate build; the trainer uses
`data/encore_bundle/`. An explicit `--replace` preserves the previous directory
as `encore_bundle.backup-<id>` before publishing the new one. Failed builds leave
the previous bundle in place.

The pretrained model revisions are pinned. MERT features have shape (6, 13, 768);
lyrics produce 384-dimensional vectors. Encoders and normalization use training
rows only. Missing modalities are masked. Preview URLs may disappear, so exact
reproduction of the reported coverage needs the original feature caches. The
original final fits used MPS; hardware/library changes may affect reproduction.
The separate `test_labels.npz` is needed only for explicitly locked scoring.

## Evaluation in an independent reproduction

The published test evaluation is already complete. These commands are for a
fresh reproduction, after model selection using validation results only. They
do not change the published result records. For the two-model, one-seed example:

```bash
python scripts/final_evaluation.py --out reproduction --lock \
  --runs summaries_reference residual_summaries_full --seeds 230 \
  --reference summaries_reference --primary residual_summaries_full \
  --rationale "Independent reproduction; model choices fixed before test scoring"
python scripts/final_evaluation.py --out reproduction --score --device cpu
```

The lock records checkpoint hashes. Scoring writes `test_predictions.npz` and
`test_receipt.json` before opening the separate test labels, then writes
`test_metrics.json` with metrics and paired artist-bootstrap comparisons.
It refuses to score a completed evaluation again. Training and scoring should
use the same device/library setup; scoring checks validation predictions agree.
This quick example has one seed; the report's final comparison used three seeds
and nine model families, selected before the original test evaluation.

After running the full grid with diagnostics, reproduce development analyses:

```bash
python scripts/encore_analysis.py --out reproduction_grid \
  --output-dir runs/reproduction_grid/analysis --skip-tsne
```

This writes `analysis.json` and plots under `figures/`. Omit `--skip-tsne` for
the representation plot. The random-split comparison requires a separately
trained random-split run passed through `--random-out`.

The post-hoc test sensitivity analysis (excluding the "Various Artists" placeholder,
report Section 6) reuses the saved test predictions and checks them against the
recorded result:

```bash
python scripts/posthoc_various_artists.py --out reproduction
```


## Historical learning-curve experiment

`configs/learning_curve.csv` is a saved aggregate from the earlier artist-grouped
training-size experiment, not a fresh result from the final grid. The analysis
script redraws its figure; it does not rerun that experiment. The companion
`configs/learning_curve_provenance.json` records source hashes, subset sizes,
seeds and the original protocol. It is separate from final-model selection.

In the full GitHub repository, the original generating code is retained under
`archive/research/scripts/aws/` (`build_learning_curve_job.py`,
`train_learning_curve_worker.py`, `import_learning_curve.py`), and its records
are under `archive/research/results/artist_learning_curve_v1/`. These historical
SageMaker workers require the original fraction bundles and infrastructure;
they are reference code, not portable entry points in this lean ZIP.

## Files

- `encore_train.py`, `final_evaluation.py`: fitting and evaluation.
- `constant_baseline.py`: training-median baseline on development data.
- `mert_models.py`, `multimodal_models.py`, `residual_fusion_models.py`,
  `hitmusicnet.py`, `artist_pairs.py`: model families, pooling and losses.
- `prepare_data.py`, `fit_preprocessing.py`, `encore_data.py`: data pipeline.
- `extract_audio.py`, `extract_lyrics_local.py`, encoder/download helpers: frozen features.
- `encore_analysis.py`: plots, follower probes and bootstrap comparisons from private
  predictions; use `--out reproduction_grid --output-dir output/analysis`.
- `configs/`: experiment grid, pinned MERT hashes, fixed lyric-audit counts and
  the small learning-curve table used by the analysis script.
- `tests/`: preprocessing checks, model checks and an end-to-end synthetic run.

The report is submitted separately. Code was developed with assistance from
ChatGPT/Codex and Claude.
