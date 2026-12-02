# Working-repository reproduction notes

For the minimal course hand-in, see `docs/CODE_SUBMISSION.md` and the root
`ENCORE_code_submission.zip`. These extended notes also cover archived experiments.

## What can be checked immediately

`python3 scripts/summarize_results.py` uses only the standard library and public
aggregate files. It checks 66 development records, seed membership, 27 locked
checkpoint identities, the lock/receipt hash and saved test means/standard
deviations. It does not load private predictions or weights. The synthetic test
suite exercises model training, masks, gradient reversal, pair sampling,
preprocessing leakage checks, checkpoint loading and one-time scoring guards.
The real test is not re-evaluated by either command.

## Data and artifacts needed for full fitting

Place the original SPD files at these exact paths:

```text
SpotGenTrack/
  Data Sources/spotify_tracks.csv
  Data Sources/spotify_artists.csv
  Data Sources/spotify_albums.csv
  Features Extracted/low_level_audio_features.csv
  Features Extracted/lyrics_features.csv
```

The dataset's recorded popularity is a snapshot; contemporaneous followers are
not verified pre-release reputation. Artist popularity is excluded. The main
cohort is single-artist tracks, with shared-preview components kept in one split.
A "Various Artists" placeholder remained in the locked cohort; its exclusion is
reported only as a post-hoc sensitivity, not a replacement primary test result.

The shortest reproduction path uses the original private processed tables,
training-fitted encoders and embedding caches:

```text
data/processed/single_artist_tracks.csv.gz
data/processed/split_manifest.csv
data/processed/preparation_metadata.json
runs/metadata_baselines_v1/models/metadata_encoder.joblib
runs/content_baselines_v1/models/content_encoder.joblib
data/processed/semantic_lyrics_all_v1/embeddings.npz
data/sahil_cache/mert-cache-v1/{extraction_summary.json,shard-*.npz}
data/mert_test/test/{extraction_summary.json,shard-*.npz}
```

The development MERT cache has4,059 shards and64,662 successful tracks;280 development
tracks retain missing-audio masks. The locked split hash is
`144941b6886cec603ba76304aeafa44b8467931cc8604262c298487e3db394a3`.
The original cache summary hash is
`ee425f50dbe7f260761165277ac46075cc44d423c314f16121727fbea1875da1`.
Embeddings are `(6,13,768)` float16 per observed track. Supplied normalizers and
feature encoders must be fitted on training data only. Never fit preprocessing
on validation or test rows. Only load joblib artifacts obtained from the team.

Assemble the bundle with:

```bash
python scripts/encore_data.py --mert data/sahil_cache/mert-cache-v1 data/mert_test/test
```

It writes `data/encore_bundle/features.npz`, `mert.npy`, `manifest.json` and a
separate `test_labels.npz`. The development trainer does not load that label file.
Bundle preparation does read the source popularity column to separate labels;
"labels read after predictions" describes the scoring script, not all prior
source-data preparation. The source CSV therefore cannot be considered a blinded
label store accessible only to an independent evaluator.

## Rebuilding preprocessing and frozen features

Do this in a fresh checkout/directory; do not replace the original artifacts.
These are slow operations and are not required to inspect the code submission.

```bash
python scripts/prepare_data.py
python scripts/train_metadata_baselines.py
python scripts/train_content_baselines.py
python scripts/audit_semantic_lyrics.py
python -m pip install -r requirements-extraction.txt
python scripts/download_lyric_model.py
python scripts/extract_lyrics_local.py --device cpu
python scripts/download_mert_model.py
python scripts/build_test_mert_manifest.py
```

The two baseline trainers create training-fitted encoders as well as earlier
baseline experiments. Preparation checks original source hashes, code and library
versions when existing processed artifacts are present. A rebuild with different
libraries may not be byte-identical; retain original artifacts for exact comparisons.

Run the bounded local MERT extractor for each manifest, choosing CPU, MPS or CUDA:

```bash
python scripts/aws/mert_stream_worker.py \
  --manifest data/mert_test/development_manifest.json \
  --output data/sahil_cache/mert-cache-v1 \
  --model-dir data/external/mert_pilot --device cpu \
  --shard-size 16 --batch-size 8 --max-seconds 3600
```

For test features, change the manifest to `test_manifest.json` and output to
`data/mert_test/test`. Extraction checkpoints are resumable; a time-limited partial
run needs repeating before bundle creation. No popularity fitting occurs in this
extractor. Missing or changed preview URLs mean newly extracted caches can differ
from the original. It is not realistic to reproduce the exact recorded coverage
without the original cache. The `aws/` path is historical: these two extractor
files support local execution and do not provision AWS resources.

MERT revision: `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`; expected model-file hashes
are in `configs/mert_model.json`. Lyric model revision:
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, frozen 384-dimensional vectors with
128-token chunks, at most16 selected chunks and weighted pooling. Raw-text quality
rules use training-only diversity flags; they are heuristic, not verified error
labels. The original development audio ran on T4 and test audio on MPS; the team
reports 48 training-clip device calibration checks. Do not infer full recording
identity from preview hashing alone.

## Development study, analysis and final scoring

Use `scripts/run_experiments.py --dry-run` to see the recorded 22-family grid.
Every reproduction should use a fresh `--out` name. Global heads select by
validation MAE; pair-objective heads select by artist-macro ranking accuracy.
Pairwise-only scores have an unidentified absolute intercept and no global MAE.
The random-split diagnostic refits numerical/genre preprocessing but retains the
originally defined lyric-risk policy; it is a split-sensitivity experiment.

`encore_analysis.py` needs private predictions and diagnostic representations in
`runs/<out>/`; aggregate JSON alone cannot recreate every figure or bootstrap.
Use `--output-dir output/reproduction_report` to preserve report artifacts.
The reported confidence intervals use seed 230, whereas MAE tables average three
seeds. Ensemble scores are separately labelled in test_metrics.json.

The original `results/encore_final_v1/test_lock.json`, `test_receipt.json` and
`test_metrics.json` are immutable records, not instructions to choose a new model
on the original test. `final_evaluation.py --lock/--score` is retained so reviewers
can inspect or reproduce the protocol on a separate, explicitly planned run;
it is not part of the default quick start. It verifies checkpoint hashes and
validation prediction agreement, saves predictions/receipt, and then loads test
labels. The synthetic smoke test exercises this flow with artificial labels only.

## Package boundaries

The allowlist in `scripts/make_submission.py` is the exact packaging rule. Report
sources and existing figures are included; datasets, lyrics, audio, embedding
matrices, checkpoints, raw predictions, local environments, downloaded pretrained
model code/weights, temporary access URLs and AWS account/provisioning packages
are excluded. No permissions or cloud infrastructure are changed by packaging.
All saved experimental numbers are preserved by cleanup. The report remains a
draft; packaging does not certify its substantive claims or submit it to a course.
