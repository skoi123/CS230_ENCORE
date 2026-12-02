# Archived development notes (through November 6, 2026)

Historical notes below do not describe the final submission status. See README.md.

# ENCORE — song popularity from audio, lyrics and artist metadata

Stanford CS230 group project. **Results snapshot: November 6, 2026.**

We predict the **recorded Spotify track popularity score (0–100)** in the
SpotGenTrack Popularity Dataset (SPD). Our question is whether song content adds
predictive information beyond observed artist reputation, including when the
artist was absent from training. A complementary analysis compares songs by the
same artist.

This README is the current partner handoff. Older reports/notebooks describe
individual stages and may contain plans that have since been completed. Use the
[experiment log](docs/EXPERIMENT_LOG.md) for their order and the
[aggregate results](results/) for exact saved numbers.

## Current work — November 6 progress snapshot

**The next research phase is underway; the full project is not finished.**

| New work | Status |
|---|---|
| Artist-grouped data-size study | **Complete and verified: 18 fits** |
| Development lyric audit and conservative availability rule | **Complete; risk flags are heuristic** |
| Frozen multilingual lyric encoder smoke test | **Passed** |
| Full semantic lyric extraction | **AWS waiting for GPU capacity; no verified output yet (3:32 p.m. Pacific)** |
| Semantic lyric predictors, pairwise training and structured fusion | **Implemented and locally checked; GPU fitting pending extraction** |
| Final test evaluation | **Not run** |

| Training songs | Metadata validation MAE | Combined MERT validation MAE |
|---|---:|---:|
| 13,399 | 9.308 | 9.013 |
| 26,495 | 9.008 | 8.674 |
| 53,626 | 8.825 | 8.361 |

Values average three model seeds on the same validation artists. Each nested
training subset has its own fitted preprocessing. The combined pipeline still
improves from half to full data; that suggests more labelled artists can help
within the tested range, without establishing data quantity as the only bottleneck.
The training-group draw is fixed and the genre vocabulary grows with data size.

[Current progress and pending work](reports/research_progress.md) ·
[Semantic/fusion/pairwise study plan](reports/multimodal_study_plan.md) ·
[Data-size findings and curve](reports/artist_learning_curve_findings.md) ·
[Exact size-study results](results/artist_learning_curve_v1/size_summary.csv) ·
[Lyric audit](reports/semantic_lyrics_audit/summary.json)

## Current findings

- Metadata is a strong benchmark: the original metadata MLP has validation MAE
  **8.833**, versus **13.035** for the constant training median.
- Adding the supplied audio/lyric statistics reaches **8.424**. Audio accounts
  for most of this gain; the incremental lyric-statistic gain is uncertain.
- Full development MERT extraction is complete: **64,662 / 64,942 songs (99.57%)**
  have usable audio representations. All **4,059 binary shards** passed validation.
- In the new, internally comparable GPU experiment, metadata + MERT reaches
  **8.450**, versus **8.826** for refitted metadata. Combining all original
  features with MERT reaches **8.361**, versus **8.426** for the refitted original
  features. This last gain is small and its bootstrap interval includes zero.
- Learned MERT layer/window pooling did not improve over fixed averaging in this
  initial run. Global error gains have not established better within-artist ranking.
- **The test partition is unscored.** Every predictive result below is development
  performance selected/evaluated using validation data. The initial The initial MERT heads have one seed; the depth/regularization follow-up has three; the depth/regularization follow-up has three;
  selected earlier baselines have three-seed checks.

Initial MERT combined model: train MAE **6.833**, validation MAE **8.361**, validation
RMSE **10.577**, Spearman **0.732**, artist-macro MAE **8.315**. It is a preliminary
candidate, not a final test-validated model.

<!-- BEGIN DEPTH_REGULARIZATION -->
## Depth and regularization follow-up — November 6

**All 39 fits are complete:** 13 prespecified configurations × seeds 230/231/232,
with the exact same combined inputs and frozen MERT representations. The test remains unscored.

| Configuration | Seed230 train MAE | Seed230 val MAE | Gap | Three-seed val mean ± SD |
|---|---:|---:|---:|---:|
| `shallow_base` | 6.833 | 8.361 | 1.528 | 8.361 ± 0.008 |
| `shallow_decay01` | 6.842 | 8.333 | 1.491 | 8.356 ± 0.023 |
| `shallow_dropout40` | 7.401 | 8.380 | 0.979 | 8.363 ± 0.024 |
| `shallow_wide_regularized` | 6.509 | 8.344 | 1.834 | 8.362 ± 0.021 |
| `residual128_regularized` | 7.347 | 8.364 | 1.017 | 8.367 ± 0.022 |

Primary selection by seed-230 validation MAE: **`shallow_decay01`**.
Its improvement over the baseline is **0.0280 points**, paired 95% interval **[-0.0081, 0.0715]**.
A smaller train/validation gap alone is not an improvement criterion. Seed repeats,
matched-size depth comparisons and all trial results are retained. This study
holds features fixed; it does not isolate MERT utility after tuning non-MERT controls.
All uncertainty remains exploratory after validation selection.

[Full follow-up findings and curves](reports/depth_regularization_findings.md) ·
[All 39 fits](results/aws_mert_regularization_v1/verified_metrics.csv) ·
[Three-seed summary](results/aws_mert_regularization_v1/configuration_summary.csv)

<!-- END DEPTH_REGULARIZATION -->

## Start here

| Partner task | Where to look |
|---|---|
| Understand the project and current results | This README |
| See everything completed, in order | [Experiment log](docs/EXPERIMENT_LOG.md) |
| Inspect exact metrics across runs | [All model metrics](results/all_model_metrics.csv) |
| Review initial MERT results and uncertainty | [MERT metrics](results/aws_mert_heads_v1/verified_metrics.csv), [paired bootstrap](results/aws_mert_heads_v1/paired_bootstrap.json) |
| Understand cohort, splits and source hashes | [Cohort record](results/cohort.json) |
| Reproduce or obtain private artifacts | [Reproducibility and sharing](docs/REPRODUCIBILITY.md) |
| Review original baseline analysis | [Metadata](reports/metadata_baseline_findings.md), [content](reports/content_baseline_findings.md), [followers](reports/follower_ablation_findings.md) |
| Review depth/regularization | [Follow-up findings](reports/depth_regularization_findings.md), [39-fit summary](results/aws_mert_regularization_v1/configuration_summary.csv) |
| Review MERT implementation and extraction | [MERT findings](reports/mert_full_extraction_findings.md), [pooling code](scripts/mert_models.py), [training worker](scripts/aws/train_mert_heads_worker.py) |
| Prepare the course milestone | [Working draft](reports/milestone_draft.md), [submission notes](reports/milestone_submission_notes.md) |

Reading the committed results requires no dataset, AWS access or GPU. The small
`results/` snapshot contains aggregate tables, configurations, learning curves and
provenance. Large datasets, audio, weights and per-track run archives stay outside
Git. The original full artifacts are required to retrain or independently rescore
predictions; a metrics CSV alone cannot reproduce training.

## Dataset and target

Source: [SpotGenTrack Popularity Dataset, version 1](https://data.mendeley.com/datasets/4m2x4zngny/1),
published June 30, 2019. The publication date is **not a verified collection date**.

| Original file | Contents / join |
|---|---|
| `spotify_tracks.csv` | Track ID, artist ID list, album ID, popularity, lyrics, preview URL and Spotify descriptors |
| `spotify_artists.csv` | Artist ID, followers, artist popularity, genres and name |
| `spotify_albums.csv` | Album ID, release date and precision, album type |
| `low_level_audio_features.csv` | 207 supplied audio statistics, joined by track ID |
| `lyrics_features.csv` | Six supplied lyric statistics, joined by track ID |

The raw audit reproduced **101,939 tracks, 56,129 artist records and 75,511 albums**.
Track `artists_id` supplies the credited-artist relationship; the artist table's
`track_id` is not used as a complete track–artist mapping. Features are joined by
ID with one-to-one checks where appropriate, never by row position. Ignore
`Unnamed: 0` in the feature files.

The target is one historical popularity observation per song. It is not future
streams, eventual success or popularity measured at a common song age. Track
popularity reflects plays and recency, but Spotify does not disclose the precise
formula/window. Artist popularity is derived from track popularity and is excluded
from all main predictors. We do not divide the target by followers or subtract
artist popularity. Followers are contemporaneous observations, not verified
pre-release reputation. Release **year** is used; true release age at collection
is unknown.

## Locked cohort and split

The main experiment uses **single-artist tracks**. The raw data has 77,845 such
tracks and 24,094 collaborations. The operational duplicate rule removes 1,547
releases, retaining **76,298 tracks from 33,591 artists**.

| Partition | Tracks | Artists | Split components | Purpose |
|---|---:|---:|---:|---|
| Training | 53,626 | 23,517 | 23,504 | Fit preprocessing and model parameters |
| Validation | 11,316 | 5,036 | 5,036 | Hyperparameters, early stopping, development analysis |
| Test | 11,356 | 5,038 | 5,038 | Reserved for final evaluation |

Split seed: **230**. We group artists connected by a known shared preview asset,
then allocate a seeded permutation of components approximately 70/15/15. This
keeps every artist and known shared preview within one partition. Percentages
are of components, so track fractions differ slightly from the nominal split.

Duplicate releases are collapsed only when artist, nonempty normalized preview
asset, normalized title and exact duration match. The lexicographically smallest
track ID is retained; popularity and modality completeness do not choose it.
This is a practical recording proxy, not complete audio fingerprinting. All known
shared-preview links are built before duplicate removal. The original duplicate
map and excluded-track records are retained privately for reversibility.

Full extraction later found **66 identical-audio-byte groups covering 134 tracks**,
13 spanning different artists, with **zero crossing train/validation**. Identical
preview bytes do not prove identical full recordings. Validation sensitivity
retains one track per observed byte hash; the locked cohort has not been changed.
Collaborations remain a separate future experiment: all credited artists would
need to be checked, and their connectivity creates a large component.

Locked split SHA-256:

```text
144941b6886cec603ba76304aeafa44b8467931cc8604262c298487e3db394a3
```

Processed table SHA-256:

```text
bb369a0a601c9670cd501ac05446ee97f6a5a1e7c12c87ccb94a6534c5e6c173
```

Do not silently regenerate a different cohort or mix its results with this one.

## What the features mean

| Feature group | Dimensions | Origin / meaning |
|---|---:|---|
| Log followers | 1 | `log1p(followers)` from the artist table |
| Release year | 1 | Album release date |
| Genres | 1,368 | Multi-hot genre vocabulary; genre must occur for at least five distinct training artists |
| Metadata flags | 4 | Missing followers/year, empty genres, rare/unseen genres |
| **Metadata total** | **1,374** | Most columns are sparse genre indicators; only one is the log follower value |
| Spotify descriptors | 13 | Acousticness, danceability, duration, energy, instrumentalness, key, liveness, loudness, mode, speechiness, tempo, time signature, valence |
| Supplied audio statistics | 207 | Chroma, mel, MFCC, spectral contrast, Tonnetz, zero-crossing and other low-level summaries |
| Supplied lyric statistics | 6 | Mean syllables/word, mean words/sentence, sentence count, word count, sentence similarity, vocabulary wealth |
| Original content-availability flags | 2 | Supplied audio-row availability and usable lyric-statistic availability |
| **Original combined input** | **1,602** | 1,374 metadata + 220 audio + six lyric statistics + two flags |
| MERT representation | 6 × 13 × 768 cached values | Six windows, 13 hidden-state outputs, 768 dimensions; pooled to a 768-value vector |
| MERT availability | 1 | Actual extraction success, distinct from supplied-feature availability |

The supplied audio features are **not MERT embeddings**. The six lyric features
are **not semantic sentence embeddings**. A lyric feature named sentence similarity
does not make the six-number vector a modern semantic language representation.
These original results do not use semantic lyric embeddings. A later multilingual
encoder smoke test has passed; full extraction and predictive comparisons are not
yet verified at this progress snapshot.

Metadata medians, scaling and genre vocabulary are fitted on training only.
Original content values use signed `log1p`, training-only median imputation and
standardization, with z-scores clipped to ±10. Availability masks are explicit;
unusable lyric features are masked even if a source row exists. All learned
preprocessing is reused for validation.

## Architecture and training

### Original MLPs

Feature vectors are concatenated, followed by two dense layers with ReLU and
dropout, then a scalar output. These models do not use attention or gated fusion.

| Original model | Input → hidden layers → output | Dropout | Trainable parameters |
|---|---|---:|---:|
| Metadata | 1,374 → 128 → 64 → 1 | 0.20 | 184,321 |
| Audio only, including availability | 221 → 256 → 128 → 1 | 0.20 | 89,857 |
| Lyric statistics only, including availability | 7 → 256 → 128 → 1 | 0.20 | 35,073 |
| Audio + lyric statistics | 228 → 128 → 64 → 1 | 0.10 | 37,633 |
| Metadata + original availability flags | 1,376 → 128 → 64 → 1 | 0.20 | 184,577 |
| Metadata + audio | 1,595 → 128 → 64 → 1 | 0.20 | 212,609 |
| Metadata + audio + lyric statistics | 1,602 → 128 → 64 → 1 | 0.20 | 213,505 |

Neural training uses MSE on training-standardized popularity, AdamW, batch 512,
maximum 60 epochs, validation-MAE stopping with patience 8 and improvement
threshold 0.005, restoring the lowest actual validation-MAE checkpoint. Predictions
are mapped back to popularity and clipped to [0,100] for selection and evaluation.
The selected metadata and combined models use learning rate 0.0003 and weight
decay 0.001. Three preset configurations per original neural family were compared;
selected configurations are saved under `results/`. Seed 230 remains primary,
with 231/232 repeats for selected families; we do not replace it with the best seed.

Simple metadata comparators include the training median/mean, ridge regression
(selected alpha 10), and histogram gradient boosting (200 iterations, learning
rate 0.08, 31 leaves, minimum leaf size 50, L2 10, feature fraction 0.5; no
random-row internal early stopping).

### Frozen MERT plus trainable prediction heads

We use [MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M), pinned revision
`12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`, with **94,371,712 frozen parameters**.
MERT was pretrained by its authors; we do not pretrain or fine-tune its weights.

```mermaid
flowchart LR
    A[30-second preview] --> B[Mono 24 kHz / six 5-second windows]
    B --> C[Frozen MERT]
    C --> D[Frame means: 6 x 13 x 768]
    D --> E[Training-only normalization]
    E --> F[Fixed averaging OR learned layer/window pooling]
    F --> G[768-value audio vector + availability]
    H[Metadata / optional original content summaries] --> I[Concatenate]
    G --> I
    I --> J[128 ReLU dropout / 64 ReLU dropout / scalar]
    J --> K[Popularity prediction]
```

The extraction caches float16 frame means for every layer/window; frame averaging
happens before popularity training. The 13 outputs comprise the initial hidden
representation plus 12 transformer layers. Normalization uses observed training
windows only, per layer/dimension, followed by clipping to ±10.

Fixed pooling uniformly averages normalized layer/window vectors. Learned pooling
trains 13 softmax layer weights and a 768 → 128 tanh → 1 attention scorer over
windows. It is invariant to window order and has no positional sequence model.
Missing audio is masked, pools to zero, and has an explicit availability flag.
All heads use 128 → 64 → 1 with ReLU/dropout 0.2, the same AdamW/MSE recipe above,
and one prespecified configuration/seed (230). MERT itself never receives updates.

| New head family | Input to regression head | Trainable parameters | Best epoch |
|---|---:|---:|---:|
| Metadata | 1,374 | 184,321 | 12 |
| Metadata + MERT availability | 1,375 | 184,449 | 12 |
| Original combined summaries | 1,602 | 213,505 | 7 |
| Original combined + MERT availability | 1,603 | 213,633 | 12 |
| Fixed MERT + availability | 769 | 106,881 | 11 |
| Metadata + fixed MERT + availability | 2,143 | 282,753 | 9 |
| Metadata + learned MERT + availability | 2,143 | 381,327 including pooling | 9 |
| Original combined + learned MERT + availability | 2,371 | 410,511 including pooling | 9 |

Controls were refitted in the same GPU environment as the MERT heads. Small
CPU/GPU/version differences mean the original metadata MAE 8.833 and refitted
8.826 are distinct runs. Use within-experiment contrasts for MERT claims.
Original `metadata_availability` means **two supplied-feature flags**; the newer
family with that same code name means **one MERT-success flag**. Likewise, new
`summaries` means metadata + all original content summaries, not content only.
Input sizes and parameter counts vary, so this is not a capacity-matched study.

## Evaluation protocol

Every model uses the same full validation cohort unless a sensitivity subset is
explicitly named. MAE and RMSE are popularity points (lower is better); Spearman
measures rank correlation (higher is better); artist-macro MAE averages each
artist's MAE equally. Constant predictors have undefined Spearman, shown as “—”.

Uncertainty uses **2,000 paired bootstrap resamples of validation artists**, keeping
all songs and competing predictions together. Positive MAE improvement means
`reference MAE − candidate MAE`. These intervals are exploratory: repeated
validation use/model selection is not accounted for, nor is all training randomness.
They are not final test intervals or causal estimates.

### Original metadata baselines

| Model | Train MAE | Val MAE ↓ | Val RMSE ↓ | Val Spearman ↑ | Val artist-macro MAE ↓ |
|---|---:|---:|---:|---:|---:|
| `training_median` | 13.421 | 13.035 | 16.405 | — | 12.064 |
| `training_mean` | 13.440 | 13.062 | 16.387 | — | 11.970 |
| `metadata_ridge` | 8.989 | 9.497 | 11.947 | 0.660 | 9.257 |
| `metadata_tree` | 8.418 | 9.025 | 11.327 | 0.692 | 9.205 |
| `metadata_mlp` | 7.831 | 8.833 | 11.235 | 0.700 | 8.851 |

Source: [metadata metrics](results/metadata_baselines_v1/validation_metrics.csv).

### Original supplied-content experiment

| Model | Train MAE | Val MAE ↓ | Val RMSE ↓ | Val Spearman ↑ | Val artist-macro MAE ↓ |
|---|---:|---:|---:|---:|---:|
| `metadata_mlp` | 7.831 | 8.833 | 11.235 | 0.700 | 8.851 |
| `audio_only` | 10.397 | 11.332 | 14.205 | 0.390 | 11.431 |
| `lyrics_only` | 11.654 | 11.903 | 14.772 | 0.304 | 11.842 |
| `content_only` | 10.084 | 11.012 | 13.829 | 0.449 | 11.101 |
| `metadata_availability` | 7.552 | 8.736 | 11.144 | 0.706 | 8.879 |
| `metadata_audio` | 7.633 | 8.455 | 10.725 | 0.724 | 8.461 |
| `metadata_content` | 7.556 | 8.424 | 10.668 | 0.728 | 8.431 |

Source: [content metrics](results/content_baselines_v1/validation_metrics.csv),
[train/validation diagnostics](results/development_diagnostics_v1/train_validation_metrics.csv).

The combined model's MAE gain over metadata is **0.408**, paired 95% interval
**[0.204, 0.625]**. Its gain over metadata + supplied-feature availability is
**0.312 [0.150, 0.471]**. Adding lyric statistics/availability to metadata + audio
adds only **0.031 [−0.030, 0.093]**; an incremental lyric benefit is not established.

### Follower ablation

| Model | Train MAE | Val MAE ↓ | Val RMSE ↓ | Val Spearman ↑ | Val artist-macro MAE ↓ |
|---|---:|---:|---:|---:|---:|
| `training_median` | — | 13.035 | 16.405 | — | 12.064 |
| `metadata_mlp` | — | 8.833 | 11.235 | 0.700 | 8.851 |
| `followers_only` | — | 10.856 | 13.616 | 0.538 | 10.136 |
| `followers_release_year` | — | 10.207 | 12.707 | 0.594 | 10.136 |
| `metadata_without_followers` | — | 9.386 | 11.971 | 0.652 | 9.537 |

Source: [follower metrics](results/follower_ablation_v1/validation_metrics.csv).
Removing followers increases MAE by **0.553 [0.382, 0.726]**. Followers alone recover
51.8% of the full metadata model's improvement over the constant median; this
specific error-reduction ratio is not variance explained or causal attribution.
Correlated feature contributions cannot be added as independent percentages.

### Latest MERT head experiment

| Model | Train MAE | Val MAE ↓ | Val RMSE ↓ | Val Spearman ↑ | Val artist-macro MAE ↓ |
|---|---:|---:|---:|---:|---:|
| `metadata` | 7.831 | 8.826 | 11.227 | 0.699 | 8.856 |
| `metadata_availability` | 7.827 | 8.834 | 11.232 | 0.699 | 8.861 |
| `summaries` | 7.549 | 8.426 | 10.674 | 0.727 | 8.453 |
| `summaries_availability` | 7.099 | 8.419 | 10.684 | 0.727 | 8.407 |
| `mert_fixed` | 9.947 | 11.107 | 13.919 | 0.449 | 11.013 |
| `metadata_mert_fixed` | 7.022 | 8.450 | 10.692 | 0.728 | 8.367 |
| `metadata_mert_learned` | 7.043 | 8.451 | 10.675 | 0.729 | 8.327 |
| `summaries_mert_learned` | 6.833 | 8.361 | 10.577 | 0.732 | 8.315 |

Source: [independently verified metrics](results/aws_mert_heads_v1/verified_metrics.csv).

| Reference → candidate | Validation MAE improvement | Paired artist-bootstrap 95% interval |
|---|---:|---|
| Metadata → metadata + fixed MERT | 0.376 | [0.129, 0.641] |
| Metadata + MERT availability → metadata + fixed MERT | 0.384 | [0.142, 0.648] |
| Metadata + fixed MERT → metadata + learned MERT | −0.001 | [−0.081, 0.066] |
| Original combined summaries → original combined + learned MERT | 0.065 | [−0.066, 0.188] |
| Original combined + MERT availability → original combined + learned MERT | 0.058 | [−0.051, 0.169] |

MERT adds information beyond metadata in this experiment. Its added value beyond
the supplied audio/lyric summaries is uncertain. Learned pooling is not better
than averaging here. MERT alone (MAE 11.107) does substantially worse than metadata.
The best combined model has a train/validation MAE gap of **1.528**; lower training
error does not establish better generalization. Multiple-seed MERT confirmation
and final held-out testing remain open.

## Robustness and quality checks

### Seed stability

| Original selected model | Seed 230 MAE | Seed 231 MAE | Seed 232 MAE |
|---|---:|---:|---:|
| Metadata | 8.833 | 8.821 | 8.845 |
| Metadata + audio | 8.455 | 8.436 | 8.463 |
| Metadata + audio + lyric statistics | 8.424 | 8.401 | 8.418 |

Full seed tables, including follower variants and content-only repeats, are in
[metadata](results/metadata_baselines_v1/mlp_seed_metrics.csv),
[content](results/content_baselines_v1/seed_metrics.csv) and
[follower](results/follower_ablation_v1/seed_metrics.csv). The original eight-family MERT experiment used only seed 230; the combined-head
depth/regularization follow-up above uses all three seeds.

### Common subsets, metadata sparsity and repeated lyrics

| Original-model sensitivity | Validation tracks | Metadata MAE | Combined MAE |
|---|---:|---:|---:|
| Both supplied content summaries available | 8,857 | 8.717 | 8.493 |
| No lyric-text match to training (includes missing text) | 6,458 | 9.017 | 8.769 |
| Lowest follower bin, defined from training | 2,346 | 9.889 | 8.348 |
| Highest follower bin, defined from training | 1,925 | 9.310 | 9.417 |
| Empty genre list | 2,270 | 11.064 | 8.910 |
| Genre tags present | 9,046 | 8.273 | 8.303 |

These overlapping descriptive subsets use the already fitted models; they were
not retrained on complete cases. The repeated-text subset is not a certified
clean/novel-lyrics population. Benefit is uneven and is larger where metadata is
sparse. Full subgroup and calibration-bin tables are in
[development diagnostics](results/development_diagnostics_v1/).

| Latest MERT sensitivity | Tracks | Metadata MAE | Original combined MAE | Original combined + MERT MAE |
|---|---:|---:|---:|---:|
| All validation | 11,316 | 8.826 | 8.426 | 8.361 |
| Successful MERT extraction only | 11,282 | 8.821 | 8.431 | 8.369 |
| One per observed preview-byte hash; missing audio retained | 11,310 | 8.823 | 8.425 | 8.361 |

Source: [MERT sensitivity](results/aws_mert_heads_v1/validation_sensitivity.csv).

### Within-artist ranking

For held-out artists with multiple songs, compare the sign of predicted song-score
differences with the sign of popularity differences. Exclude equal-target pairs;
predictions differing by at most 0.0001 receive half credit. These are evaluations
of absolute-score models, not models trained with pairwise loss.

| Latest model | Same-artist accuracy | Same-artist, same-album accuracy |
|---|---:|---:|
| Metadata | 55.36% | 50.00% |
| Original combined summaries | 53.78% | 51.70% |
| Metadata + fixed MERT | 53.14% | 50.85% |
| Metadata + learned MERT | 52.70% | 51.48% |
| Original combined + learned MERT | 54.96% | 52.64% |

Same-artist evaluation has **61,189 unequal-target pairs from 1,856 artists**;
same-album evaluation has **12,629 pairs from 733 artists**. Bootstrap comparisons
are saved in [within-artist uncertainty](results/aws_mert_heads_v1/within_artist_bootstrap.json).
The combined model's same-artist gain over the new summaries control is 1.18
percentage points, interval [−0.43, 2.67]; there is no clear ranking improvement.
Same-album metadata predictions tie, explaining its 50% accuracy. Global MAE and
within-artist ranking answer different questions.

### What was verified

- Raw joins/counts and allowed inputs; no artist popularity or IDs as predictors.
- Artist/component/known-preview separation and exact development membership.
- Training-only encoding/imputation/scaling and explicit missing-modality handling.
- Reloaded original models reproduce saved predictions; artifact hashes checked.
- MERT checkpoint loaded strictly; float16 reference cosine at least 0.999775
  against float32 in the GPU benchmark.
- Streaming shard hashes, finite values, dimensions, offsets, IDs and receipts;
  resumed committed shards are not reinferred by default.
- Missing-window masks, finite all-missing pooling and pooling gradient flow.
- All 4,059 full-cache binary shards checked before new head training.
- New heads saved/reloaded with matching validation predictions in the worker;
  local import checked checkpoint structure, prediction membership and recomputed
  MAE/RMSE/Spearman/artist-macro MAE.

Focused tests live in [tests/](tests/). The documentation compilation itself does
not rerun model training or score test data.

## Missing data and lyric readiness

Coverage below describes the complete locked cohort, including reserved test
**input availability**, not test prediction performance.

| Field | Present / total retained | Treatment |
|---|---:|---|
| Followers and release year | 76,298 / 76,298 | Observed historical table values |
| Spotify descriptors | 76,298 / 76,298 | Original supplied descriptors |
| Genre tags | 61,220 / 76,298 | Empty lists retained with a flag |
| Supplied low-level audio row | 76,274 / 76,298 | Train-fitted imputation and availability flag |
| Usable supplied lyric statistics | 60,320 / 76,298 | Mask sentinel values; train-fitted imputation and flag |
| Raw usable lyric text | 65,066 / 76,298 | Semantic extraction submitted; no verified predictive result yet |
| MERT, development only | 64,662 / 64,942 | Masked zero vector + extraction-success flag |

Full MERT failures: **273 outside the current six-full-window/30-second policy,
four invalid waveforms under that policy, three HTTP 404s**. Do not describe all
280 as dead URLs. Training has 246 failures and validation 34. We can continue
without filling these with fabricated audio; incomplete audio is explicit.

A recovery sidecar found four observed lyric texts and ten lyric-statistic rows
from matching excluded duplicate releases, affecting 11 distinct retained tracks.
It includes donor provenance but is **not applied** to the locked cohort/models;
matching lyrics to the recording still needs review. Current followers should
not be substituted for historical followers. See the
[recovery findings](reports/missing_data_recovery_findings.md).

Lyric quality is a larger unresolved issue than MERT coverage. A heuristic
150-text training sample estimated 91 English, 20 Spanish and other languages;
these are not verified population proportions. Development repetition auditing
found 8,834 repeated normalized-text groups covering 33,107 tracks; 4,858 validation
tracks share normalized text with training. Some spoken-word/chapter titles appear
to have unrelated repeated lyric text. Covers can legitimately share lyrics, so
repetition alone is not an error/deletion rule. No automatic language filtering
or alignment-based exclusion has changed the cohort.

## AWS execution and cost log

Completed jobs used **SageMaker `ml.g4dn.xlarge` (Tesla T4), `us-west-2`** with an
existing SageMaker quota. The earlier EC2 quota request was not required for these
SageMaker runs. The execution role remained scoped to project inputs/outputs and
associated image/log access. No credentials are needed to review this repository.

| Completed stage | Tracks attempted / scope | Billable seconds | Estimated compute USD |
|---|---|---:|---:|
| GPU reference/throughput benchmark | 12 previews | 370 | 0.0756 |
| Streaming coverage pilot | 1,000; 994 successful | 569 | 0.1163 |
| Full development extraction | 64,942; 64,662 successful | 14,921 | 3.0505 |
| Cache validation + eight head families | 64,942 development rows | 570 | 0.1165 |
| Regularization/depth study | 39 fits, same development inputs | 2,476 | 0.5062 |
| Artist-grouped data-size study | 18 fits, nested training sets | 801 | 0.1638 |
| **Completed-job total** | | **19,707** | **4.0290** |

Estimates use the recorded **$0.736/hour** rate, before credits, excluding S3,
requests and logs. They are not an AWS billing statement or current price quote.
The authorized allowance was $10. These totals exclude the submitted semantic job
until its receipt is verified. Completed jobs stopped automatically; private cached
inputs/results/logs still persist and can incur storage charges.

Full extraction worker time was **4.018 hours**, completing at **9:27 PM Pacific
November 5**. The head job completed at **10:40 PM Pacific November 5**: cache
validation plus all training took **235.9 seconds**, while total billable runtime
was **570 seconds**. The earlier two-hour head-job figure was a **maximum runtime
limit**, not its eventual duration. Peak head-job CUDA allocation was **10.03 GiB**.

The 12-clip benchmark measured 12.568 clips/second for inference alone. Its 1.435-hour
projection excluded downloads/setup and is superseded by the measured full run.
The 1,000-track end-to-end pilot projected about 4.2 hours. Distinguish pilot
projections, actual worker duration and AWS billable time.
See [machine-readable compute log](results/aws_compute_log.json).

## Reproduce and collaborate

Read [the full setup and artifact guide](docs/REPRODUCIBILITY.md) before running.
The raw SPD files and private run archives are intentionally excluded from Git.
The baseline environment recorded Python **3.13.11**, NumPy **2.2.4**, pandas
**2.3.3**, SciPy **1.17.0**, scikit-learn **1.8.0**, PyTorch **2.10.0**.
[requirements-baseline.txt](requirements-baseline.txt) records core versions;
[optional dependencies](requirements-optional.txt) support notebooks/feasibility.
MERT extraction uses a separate pinned environment, described in the guide.

From the project root, after installing dependencies and obtaining raw files:

```bash
# Preparation and checks; no training or network downloads
python scripts/audit_data.py
python scripts/prepare_data.py
python -m unittest discover -s tests -v

# Original experiments, in dependency order (writes/replaces run outputs)
python scripts/train_metadata_baselines.py
python scripts/train_content_baselines.py
python scripts/train_follower_ablation.py
python scripts/evaluate_development_robustness.py

# Refresh the small partner-review snapshot from existing verified run outputs
python scripts/compile_results.py
```

Archive completed runs before retraining. A different cohort or dependency set
may not reproduce numerical results exactly; the preparation pipeline deliberately
rejects incompatible provenance for an existing cohort. `--rebuild` is an explicit
cohort replacement, not a routine fix for a hash error.

Notebook builders read existing artifacts (the EDA builder also reads prepared
data); they execute their generated notebooks and require a `python3` Jupyter
kernel. They do not train models:

```bash
python scripts/build_eda_notebook.py
python scripts/build_baseline_notebook.py
python scripts/build_content_notebook.py
python scripts/build_model_review_notebook.py
```

Notebooks 01–04 document the original preparation, baselines, feasibility and
local pilot. **The later full MERT comparison is in `results/aws_mert_heads_v1/`,
not a fifth notebook.**

MERT cloud scripts are research execution code, not a one-command fresh-account
setup. They reference the original account's reviewed configuration and depend
on private pretrained weights, cached shards, manifests and baseline encoders.
Do not launch a duplicate paid run just to view results. The guide explains how
partners obtain those artifacts and which steps are local versus paid execution.

## Repository map

```text
README.md                         Current project handoff
results/                          Small aggregate metrics, configs, curves, hashes
  all_model_metrics.csv           Cross-run index; retain experiment labels
  artifact_index.json             Source paths and SHA-256 for snapshot files
  cohort.json                     Cohort accounting and source/split hashes
  aws_mert_heads_v1/              Latest verified comparisons and robustness
scripts/                          Preparation, training, evaluation, notebook builders
  aws/                            Extraction, validation, job packaging/import tools
  compile_results.py              Refreshes aggregate snapshot without training
notebooks/01_...04_...ipynb         Executed original-stage notebooks
reports/                          Detailed stage findings, audits, figures, draft
  milestone_draft.md               Working draft; requires team/template review
tests/                            Focused pipeline/model/evaluation tests
docs/EXPERIMENT_LOG.md             Ordered experiment and implementation record
docs/REPRODUCIBILITY.md            Setup, dependencies, private artifact handoff
SpotGenTrack/                     Local original CSVs (ignored)
data/                             Local processed cohort/audio/weights (ignored)
runs/                             Local checkpoints/predictions/raw receipts (ignored)
output/                           Local cloud bundles/configuration (ignored)
```

`.gitignore` prevents common bulk data, checkpoints, local environments, credentials
and generated cloud bundles from being newly added. It does not untrack any file
already committed. The team repository is [skoi123/CS230_ENCORE](https://github.com/skoi123/CS230_ENCORE).
The [sharing guide](docs/REPRODUCIBILITY.md#sharing-on-github) lists what belongs in
Git and what must be obtained separately.

## Remaining work and claim boundaries

| Status | Work |
|---|---|
| Complete | Raw audit, single-artist preparation, frozen split and overlap checks |
| Complete | Constants/ridge/tree/metadata MLP, supplied-content MLPs, follower ablation |
| Complete | Development diagnostics, selected baseline seeds, lyric/audio feasibility |
| Complete | Local/GPU MERT pilots, full development extraction, eight head families |
| Complete | Binary-cache validation, result import, paired uncertainty and sensitivities |
| Complete | Depth/regularization comparison on combined MERT inputs: 39 fits, three seeds |
| Open | Repeat matched MERT vs non-MERT ablation controls across seeds |
| Complete | Artist-grouped data-size study; development lyric audit and encoder pilot |
| Submitted / not yet verified | Full semantic lyric extraction |
| Open | Semantic lyric prediction branch and quality-policy comparisons |
| Open | Train same-artist pairwise objective; same-album sensitivity |
| Open | Artist-grouped out-of-fold metadata residual experiment |
| Open | Gated residual fusion / optional follower adversary, if justified by priorities |
| Open | Collaboration experiment with all credited artists checked |
| Open | Lock final model/cohort decisions, then obtain test features and score test once |
| Open | Team-authored interpretation, official milestone/final templates and poster |

Held-out artists are not necessarily newly established artists. Contemporaneous
followers, incomplete recording deduplication, unknown MERT pretraining overlap,
multilingual/misaligned lyrics, 30-second chunked context and repeated validation
selection limit conclusions. Pairwise comparisons remove a shared additive artist
intercept; they do not establish causality. Gated fusion would not guarantee
metadata-residual learning, and a follower adversary would not guarantee removal
of artist reputation. These proposed methods have not been implemented as trained
experiments. No future-stream, causal or final-test performance claim is supported.

For the course, the milestone is due **November 10, 2026 at 11:59 PM PST**, at most
three pages excluding references, using the provided template. Final report is due
**December 4, 2026 at 11:59 PM PST**, at most five pages excluding references,
contributions and appendix, using the required LaTeX template. Verify submission
entries/announcements with the team. The working draft is not submission-ready:
authors, contributions, template fit and interpretation need team review.

## Sources and assistance record

- Martín-Gutiérrez et al., [SPD v1](https://doi.org/10.17632/4m2x4zngny.1), 2019.
  Attribute the dataset and review its CC BY 4.0 terms; preview audio and lyric
  availability are separate from the dataset's metadata license.
- Li et al., [MERT paper](https://arxiv.org/abs/2306.00107) and
  [checkpoint/model card](https://huggingface.co/m-a-p/MERT-v1-95M).
- Spotify [track reference](https://developer.spotify.com/documentation/web-api/reference/get-several-tracks).
- CS230 [project page](https://cs230.stanford.edu/project/),
  [milestone announcement](https://edstem.org/us/courses/106808/discussion/8443377),
  [final-report announcement](https://edstem.org/us/courses/106808/discussion/8486777).

Codex assisted with course/proposal research, data and model code, execution,
verification, experiment logging, notebooks, and this documentation/draft.
Project partners should inspect the implementation, verify interpretation, own
the conclusions, and record individual contributions and AI assistance in the
course-required location. This handoff does not assign contributions to teammates.
