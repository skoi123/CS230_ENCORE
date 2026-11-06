# Reproducing ENCORE and sharing with partners

Current snapshot: November 6, 2026. See the [README](../README.md) for results and
[experiment log](EXPERIMENT_LOG.md) for what has actually been run.

## Three levels of access

| Goal | Needed |
|---|---|
| Read/compare results | GitHub checkout; README, results and reports; no AWS/data/GPU |
| Recompute metrics and inspect saved models | Original private run archives plus processed cohort and exact split; Python environment |
| Retrain/extract features | Original SPD files, prepared cohort, compatible environments; cached MERT shards or fresh audio extraction; GPU for the existing cloud worker |

The GitHub snapshot is a review package, not a claim that all training inputs are
in Git. `results/` deliberately contains no audio, raw lyrics, checkpoints or
per-track prediction tables. Aggregate tables and confidence intervals cannot
independently recreate predictions.

## Local baseline setup

Use an isolated environment. Original baseline experiment records give Python
3.13.11, NumPy 2.2.4, pandas 2.3.3, SciPy 1.17.0, scikit-learn 1.8.0 and PyTorch
2.10.0. Supporting package pins in the requirements files were observed in the
current workspace. These files are not a full dependency lock or a guarantee of
bit-for-bit reproducibility on every platform, and a clean installation has not
been tested as part of this documentation task.

```bash
python3.13 -m venv .venv-baseline
source .venv-baseline/bin/activate
python -m pip install -r requirements-baseline.txt
# For plots, executed notebooks, and optional network feasibility checks:
python -m pip install -r requirements-optional.txt
python -m ipykernel install --user --name python3 --display-name 'ENCORE baseline'
```

The notebook builders request the kernel named `python3`; register/select the
intended environment accordingly. The `soundfile==0.14.0` optional baseline
package is not the version used by the separate MERT extraction environment.

## Obtain and place original data

Obtain [SPD v1](https://data.mendeley.com/datasets/4m2x4zngny/1). Preserve source
file bytes, names and paths rather than resaving CSVs in a spreadsheet editor:

```text
SpotGenTrack/
  Data Sources/
    spotify_tracks.csv
    spotify_artists.csv
    spotify_albums.csv
  Features Extracted/
    low_level_audio_features.csv
    lyrics_features.csv
```

Source SHA-256 values are in [results/cohort.json](../results/cohort.json), under
`provenance.source_sha256`. Full local input size is roughly 738 MiB; processed
cohort artifacts add roughly 98 MiB. Original file hashes, rather than these
rounded storage sizes, establish identity.

Run `python scripts/audit_data.py` and `python scripts/prepare_data.py`. An existing
cohort is guarded against changed source files, pipeline code, seed or relevant
package versions. If a check fails, investigate the mismatch. `--rebuild` replaces
cohort artifacts and should only follow an intentional reviewed cohort change;
archive old experiment outputs first. Regenerated compressed files/hashes may
require comparison with the original archive before they can be treated as the
identical historical run. The simplest way to keep exact experiment identity is
to obtain the original prepared cohort with its manifest and hashes from the team.

Important processed files:

| Local artifact | Purpose |
|---|---|
| `data/processed/single_artist_tracks.csv.gz` | Retained joined tracks and masks; contains raw/clean lyrics |
| `data/processed/split_manifest.csv` | Frozen track/artist/component memberships |
| `data/processed/preparation_metadata.json` | Input/output/code hashes and allowlists |
| `data/processed/excluded_tracks.csv` | Exclusions and reasons |
| `data/processed/duplicate_map.csv` | Removed-release to representative mapping |
| `data/processed/observed_recovery_v1/` | Unapplied recovery sidecar/provenance |

The 207-column supplied audio matrix remains in the original feature CSV. Join
by track ID, never position. Keep test targets out of model selection/evaluation.
Reading test input availability during preparation/recovery is not test scoring.

## Original training and diagnostics

From the project root, in this order:

```bash
python -m unittest discover -s tests -v
python scripts/train_metadata_baselines.py
python scripts/train_content_baselines.py
python scripts/train_follower_ablation.py
python scripts/evaluate_development_robustness.py
```

Content training reuses the metadata encoder and original metadata predictions;
follower training also depends on the metadata artifacts. These scripts write or
replace fixed `runs/*_v1/` locations. Archive completed runs and record hashes before
rerunning. Do not combine new checkpoints with old predictions/configurations.
Selected configuration and best-checkpoint details are in the aggregate snapshot;
full model files, fitted encoders, per-track predictions and source snapshots stay
in the original private run directories.

Optional feasibility scripts `check_content_feasibility.py` and
`audit_lyric_repetition.py` use the prepared data. The former makes network audio
requests when clips are uncached. The recovery script can consult outside sources;
it is not required to reproduce the locked baseline results and did not replace
the cohort used by those models.

The four `build_*_notebook.py` scripts listed in the README execute generated
notebooks using the `python3` kernel. Edit builder source for persistent changes;
direct edits to generated notebooks are overwritten on regeneration.

## MERT environments and original recipe

| Stage | Recorded environment |
|---|---|
| Local six-clip extraction | Python 3.9.23, PyTorch 2.8.0, Transformers 4.38.2, NumPy 1.23.3, tokenizers 0.15.2, soundfile 0.13.1; Apple MPS |
| SageMaker extraction | Official PyTorch 2.8.0 GPU / Python 3.12 / CUDA 12.9 training image; isolated Transformers 4.38.2, tokenizers 0.15.2, NumPy 1.26.4, SciPy 1.13.1, soundfile 0.13.1 |
| SageMaker popularity heads | PyTorch 2.8.0+cu129, NumPy 1.26.4, SciPy 1.13.1; no Transformers forward pass during head training |

The original `.venv-mert` inherited other local packages; it is not a portable
lockfile. Follow the model card and pinned revision for a new extraction setup,
then use the implemented smoke/reference checks before treating its features as
compatible. AWS entry scripts record actual package-install instructions.

Checkpoint `m-a-p/MERT-v1-95M`, revision
`12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`, is loaded with a strict native state-dict
check, including legacy weight-norm migration. Input: mono 24 kHz, six five-second
windows. Inference: frozen model, float16 autocast, eight windows per batch. Output:
per-window frame means for 13 outputs × 768 values. Byte hashes of downloaded
previews are recorded. Audio outside the currently validated duration/waveform
policy becomes an explicit failed observation.

Each shard is uploaded before its receipt/commit marker. The resume controller
checks identity/hash/membership and skips committed attempts; retrying failures
is explicit. Concurrent MP3 decoding uses temporary files because the original
in-memory decoder crashed locally; reference checks passed after the correction.

## Private artifacts needed for MERT retraining

Obtain these through the team's agreed private artifact storage, not a public Git
commit. No new bucket/role/account access has been created for partners.

1. Exact processed cohort and split, with the hashes in the README.
2. `runs/metadata_baselines_v1/models/metadata_encoder.joblib` and
   `runs/content_baselines_v1/models/content_encoder.joblib`, plus their original
   run configurations/hashes. Load only the team's trusted artifacts.
3. `runs/aws_mert_full_v1/`: extraction summary, coverage table and overlap audit.
4. Full extraction's 4,059 `(N,6,13,768)` float16 shards and committed summary,
   about 7–8 GiB before/depending on compression. They remain in private project S3;
   they are not all downloaded into this workspace. The final pooled feature file
   is insufficient for reproducing learned window pooling.
5. `output/aws_mert_heads/`: original training input NPZ, training configuration,
   worker/pooling source, reviewed job specification and integrity record.
6. `runs/aws_mert_heads_v1/`: eight `.pt` checkpoints, MERT normalizer,
   predictions NPZ, cache audit, metrics, curves, job receipt and verified hashes.
7. For fresh extraction, pinned pretrained model files and manifests/preview URLs.

The final test MERT extraction has not run. Final testing requires its own
locked, documented feature acquisition after model/cohort decisions are fixed.

`scripts/aws/build_mert_heads_job.py` builds local inputs from the exact baseline
encoders, cohort and full-cache audit. It does not itself launch a job.
`scripts/aws/train_mert_heads_worker.py` expects SageMaker channel paths and CUDA;
it is not a general-purpose local CLI. Cloud packaging/helpers retain the
original account/region/bucket configuration. Adapt and review them for another
account rather than treating them as an automatic installer. Existing IAM
creation is not part of partner access or a local review workflow.

An existing authenticated original CloudShell can inspect a completed job using
the packaged `sagemaker_cloud.py status` action; `retrieve` downloads only its model
artifact. Completed-head output can be wrapped as a tar.gz containing exactly
`model.tar.gz` and `job_description.json`, then verified locally with:

```bash
python scripts/aws/import_mert_heads.py /path/to/encore_heads_results.tar.gz
```

The importer depends on the original local `output/aws_mert_heads/`, full-cache
audit and processed album memberships. It rejects unexpected job/input identities,
checks exact prediction rows/targets/masks, verifies reported metrics and state-dict
structures, and writes the paired bootstrap and ranking/subset diagnostics. It does
not launch AWS resources or require AWS credentials locally. Its original-version
job identity is intentionally fixed; a new experiment needs versioned configuration,
not bypassed checks. Original workers also verify saved/reloaded predictions.

## Aggregate export and integrity checks

`python scripts/compile_results.py` copies small aggregate artifacts from complete
local runs, checks recorded source hashes where available, gathers original
learning curves/tuning logs, and writes `results/artifact_index.json`. It makes no
network requests, trains no model and computes no test metric. It requires the
original private source artifacts; it is not required just to read GitHub results.

Verify the committed snapshot using only Python's standard library:

```bash
python - <<'PY'
import hashlib,json
from pathlib import Path
root=Path('results')
index=json.loads((root/'artifact_index.json').read_text())
for name,record in index['files'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==record['sha256'], name
assert index['test_scored'] is False
print('Aggregate result hashes match')
PY
```

## Sharing on GitHub

Include `README.md`, `docs/`, `results/`, `scripts/`, `tests/`, the small notebooks,
selected reports/figures, dependency files and `.gitignore`. `results/` includes
114 aggregate artifacts at this snapshot, with exact source paths and hashes.
Keep the experiment identifier when comparing rows: model names and availability
flags have different meanings across original versus refitted MERT experiments.

`.gitignore` excludes the original/processed dataset, model/audio/embedding caches,
local environments, common credential files, transfer packages and full local
runs/output. `reports/data_audit.json` is excluded because it includes example
lyric strings; its aggregate counts are preserved in `results/cohort.json`.
Source code still records original cloud resource configuration; it is not a
credential, but partners must adapt it before executing in their own accounts.
No existing dataset/artifact files have been deleted or moved.

The team selected [skoi123/CS230_ENCORE](https://github.com/skoi123/CS230_ENCORE)
for the code and small review artifacts. Large inputs/checkpoints stay in the
original private artifact storage. Creating this handoff does not grant partners
AWS access or supply the ignored data/model archives.
A public release requires a deliberate decision about dataset/lyric/audio and
checkpoint redistribution rights; the review snapshot does not include those
assets. Do not assume the dataset's metadata license grants every preview/lyric
or model-weight redistribution right.

Historical reports are retained as stage records. The README and experiment log
identify later completed work so partners do not mistake an old “next step” for
current status. The course draft still needs team verification, authors,
contributions and formatting in the required template.

## Completed depth and regularization follow-up

The follow-up trained 13 configurations across seeds 230/231/232 (39 fits) using
identical combined context/MERT features. Aggregate settings, chosen epochs, full
train/validation metrics, epoch logs and uncertainty are under
`results/aws_mert_regularization_v1/`. The original seed-230 baseline predictions
reproduced exactly (maximum difference 0). Nine focused MERT/cache/model tests passed.

New implementation: `scripts/regularized_mert_models.py` and
`scripts/aws/train_regularized_heads_worker.py`; packaging:
`scripts/aws/build_regularized_heads_job.py`; independent import:
`scripts/aws/import_regularized_heads.py`. The original encoders, input NPZ,
normalizer and all 4,059 shards were reused; the new job did not re-extract audio.
Before fitting, the worker reproduced the original checkpoint and verified exact
reference hashes and cache identities. It saved/reloaded every new checkpoint.

Private `runs/aws_mert_regularization_v1/` holds the 39 checkpoint files, per-track
predictions, receipt and normalization/reference checks. The corresponding reviewed
cloud package is `output/aws_mert_regularization/`. The existing role was reused,
with reference artifacts staged into its already approved input prefix. No new
account access was granted to teammates. A result bundle with `model.tar.gz` plus
`job_description.json` can be imported with:

```bash
python scripts/aws/import_regularized_heads.py /path/to/encore_regularization_results.tar.gz
python scripts/compile_results.py
python scripts/build_regularization_report.py
```

These commands require the original private artifacts described above. The report
builder reads verified results and updates the follow-up section in README; it does
not train models. Configuration selection uses seed-230 validation MAE; repeats
assess stability. No deeper head clearly improves validation, and a smaller gap
alone is not treated as success. No test scores were produced.

## New research-phase progress snapshot

`artist_learning_curve_v1` has completed 18 fits: nested training components at
25/50/100%, metadata and combined MERT pipelines, three model seeds. Metadata and
content preprocessing, MERT normalization and target scaling are refitted per
fraction. `scripts/research_data.py` defines label-independent nested membership;
`scripts/aws/build_learning_curve_job.py` packages the inputs; the matching worker
and importer record/verify identities. The full-size seed-230 predictions exactly
reproduce both original references. Validation metrics were independently recomputed;
training metrics are worker-reported because training predictions were not exported.

Aggregate results are in `results/artist_learning_curve_v1/`. Original private inputs
and fraction encoders are under `output/aws_learning_curve/`; model archives and
membership records are under `runs/artist_learning_curve_v1/`. One fixed group draw
is used; the three repeats vary initialization/shuffle rather than group composition.

Semantic preparation is separate. `scripts/audit_semantic_lyrics.py` reads development
text without popularity targets, defines training-only diversity flags, and writes
private raw texts/review samples under `data/processed/semantic_lyrics_v1/`. Only
the aggregate audit is shared. The conservative availability rule uses Unicode
letter counts rather than whitespace-word minima. It does not remove songs or
certify lyric alignment; broad-text ablation and availability controls are planned.

`scripts/download_lyric_model.py` downloads the pinned public multilingual MiniLM
checkpoint, verifying model hashes. `scripts/semantic_lyric_encoder.py` implements
128-token chunks and masked pooling; the frozen eight-excerpt pilot passed.
The cloud extraction entry pins Transformers4.38.2, tokenizers0.15.2 and NumPy1.26.4
inside the original PyTorch2.8 GPU image. Local smoke testing reused `.venv-mert`.
The model download folder contains large weights and is ignored by Git.

`scripts/aws/build_semantic_lyrics_job.py` packages a label-free, development-only
manifest; `extract_semantic_lyrics_worker.py` encodes it in our AWS job. Texts are
not sent to a remote inference API. The job was submitted, but its outputs have
not yet been imported/verified at this snapshot. Semantic prediction, pairwise-loss
and structured fusion training have not been completed or claimed. See
`reports/research_progress.md` for the explicit status of each part.

## Semantic result verification and planned fitting

After AWS extraction completes, download a bundle containing `model.tar.gz` and
`job_description.json`, then run `scripts/aws/import_semantic_lyrics.py` on it.
The importer checks reviewed inputs/job identity, every shard hash, every track's
exact-text vector mapping, frozen model identity, unit norms, missing-text zero
padding and development membership. It writes private artifacts under
`runs/semantic_lyrics_v1/`. Do not rerun the original preparation scripts during
an active job: regenerated archives can change the reviewed input hashes.

`scripts/aws/build_multimodal_job.py` refuses to package fitting inputs before
that verification succeeds. The planned42-fit study is described in
`reports/multimodal_study_plan.md`; building a package does not launch it.
The controller must stage the verified semantic embeddings and summary under the
existing approved input prefix, preserving their hashes. The execution role is
not broadened to read output prefixes. `train_multimodal_worker.py` revalidates
MERT shards and semantic input identity before fitting. `import_multimodal.py`
independently recomputes global and within-artist metrics, checks train-only
normalizers and baseline reproduction, and creates aggregate comparisons.

Local checks use `.venv-mert/bin/python -m unittest discover -s tests` with the
patterns `test_semantic*.py`, `test_multimodal_research.py` and
`test_mert_models.py`. These checks pass, but GPU training is pending and no
semantic/fusion/pairwise predictive results are yet claimed.
