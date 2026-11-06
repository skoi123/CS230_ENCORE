# ENCORE: Audio and Lyrics for Popularity Prediction Beyond Artist Metadata

**Authors:** [Confirm full names of all team members]

Working milestone draft, November 5, 2026. Transfer into the required course
template before submission; the three-page limit has not yet been verified in
that template. All performance results below are validation results.

## Introduction

Song popularity reflects both content and artist reputation. We investigate
whether audio and lyrics improve prediction beyond observed artist metadata,
including for artists absent from supervised training. A complementary analysis
compares songs by the same artist, reducing the influence of a shared additive
artist intercept. Our target is the recorded Spotify popularity score (0–100).
This is prediction of a historical snapshot, not future streams or popularity
at a fixed time after release. Held-out artists need not be newly established.

Our initial experiments establish neural and non-neural baselines, audit
recording overlap and modality quality, and test whether content adds predictive
information under an artist-disjoint split. We have also completed a small
frozen-MERT extraction pilot; MERT-based popularity training remains future work.

## Dataset and evaluation design

We use version 1 of the SpotGenTrack Popularity Dataset [1], published in 2019.
The publication date is not a verified collection timestamp. We reproduced counts
of 101,939 tracks, 56,129 artist records, and 75,511 albums. Track artist lists
and album IDs define the joins. The primary experiment uses single-artist tracks;
collaborations are deferred because overlapping artist credits complicate strict
artist separation.

Among 77,845 single-artist tracks, we removed 1,547 repeated releases using an
operational rule requiring identical artist credits, nonempty preview asset,
normalized title, and exact duration. Retention is deterministic and independent
of popularity. Artists connected by known shared preview assets are assigned
together. The resulting 76,298 tracks from 33,591 artists are partitioned by artist
components with seed 230: 53,626 training tracks (23,517 artists), 11,316 validation
tracks (5,036 artists), and 11,356 test tracks (5,038 artists), targeting 70/15/15.
Known artist and preview-asset overlaps are zero across partitions. Unrecognized
duplicate recordings may remain. Test labels have not been used for model scoring.

Metadata consists of log(1 + followers), release year, 1,368 genre indicators
selected using training artists, and four missing/rare-category flags (1,374
inputs). We exclude artist popularity because it is derived from track popularity.
Followers are contemporaneous observations and cannot establish pre-release
reputation. Audio includes 13 Spotify descriptors and 207 supplied low-level
summaries; lyrics include six supplied stylometric statistics. These are neither
MERT nor semantic text embeddings. Modality availability flags are explicit.
Imputation, scaling, and genre vocabulary are fitted on training data only.

Missing data is retained with training-derived imputation. On validation, eight
tracks lack low-level audio summaries, 2,451 lack usable lyric statistics, and
1,815 lack usable raw lyric text. These are distinct availability definitions.
All validation tracks have followers, release year, and Spotify audio descriptors.
Raw lyrics are multilingual, and repeated texts sometimes appear attached to
spoken-word chapter titles. We have not automatically repaired or excluded these
cases. Semantic lyric experiments require alignment review.

We report MAE, RMSE, Spearman correlation, and artist-macro MAE (average of each
artist's MAE). Model selection uses validation. Exploratory uncertainty intervals
resample validation artists 2,000 times, preserving paired predictions.

## Approach and training

Baselines include a training-median predictor, metadata ridge regression, and
histogram gradient boosting. Neural predictors concatenate the selected features
and apply two dense layers with ReLU and dropout followed by a scalar output.
The selected metadata and combined models use hidden widths 128 and 64, dropout
0.2, learning rate 0.0003, and weight decay 0.001. The combined input has 1,602
dimensions, including two modality flags, and 213,505 trainable parameters; the
metadata model has 184,321. Standalone audio and lyric models use widths 256 and
128. These comparisons are not fully capacity matched.

We train with AdamW and mean squared error on training-standardized popularity,
batch size 512, and a maximum of 60 epochs. Validation-MAE early stopping has
patience eight; we restore the best checkpoint. We try three preset configurations
per model family. Predictions are rescaled and clipped to [0,100] for evaluation.
The combined checkpoint was selected at epoch seven. Attention pooling, gated
fusion, explicit residual learning, and follower-adversarial training are not
implemented in these predictors.

## Partial results and interpretation

All rows use the same validation cohort. Errors are popularity points; lower
MAE/RMSE is better. “Lyric” below means lyric statistics.

| Model | MAE | RMSE | Spearman | Artist-macro MAE |
| --- | ---: | ---: | ---: | ---: |
| Training median | 13.035 | 16.405 | — | 12.064 |
| Metadata ridge | 9.497 | 11.947 | 0.660 | 9.257 |
| Metadata boosted tree | 9.025 | 11.327 | 0.692 | 9.205 |
| Metadata MLP | 8.833 | 11.235 | 0.700 | 8.851 |
| Audio + lyric MLP | 11.012 | 13.829 | 0.449 | 11.101 |
| Metadata + availability MLP | 8.736 | 11.144 | 0.706 | 8.879 |
| Metadata + audio MLP | 8.455 | 10.725 | 0.724 | 8.461 |
| Metadata + audio + lyric MLP | **8.424** | **10.668** | **0.728** | **8.431** |

The combined model improves MAE by 0.408 points (4.6%) over metadata, with paired
artist-bootstrap interval [0.204, 0.625]. Its gain over metadata plus availability
flags is 0.312 [0.150, 0.471], suggesting missingness indicators do not explain
the full gain. Audio captures most of the improvement. Adding lyric statistics
and their availability flag to metadata plus audio improves MAE by only 0.031
[-0.030, 0.093]; this does not establish an incremental lyric benefit.

Metadata/combined training MAEs are 7.831/7.556, compared with validation
8.833/8.424. Across seeds 230, 231, and 232, combined validation MAEs are
8.424, 8.401, and 8.418. Seed 230 remains primary. Intervals condition on selected
models and do not account for validation tuning. No test performance is claimed.

Sensitivity analyses show metadata/combined MAEs of 8.717/8.493 on 8,857 tracks
with complete summaries. Improvements vary by subgroup: 9.889 to 8.348 in the
lowest follower bin, versus 9.310 to 9.417 in the highest. Empty-genre tracks
improve from 11.064 to 8.910; genre-present tracks change from 8.273 to 8.303.
These overlapping descriptive groups suggest content is useful when metadata
is sparse, without identifying a causal mechanism.

Global MAE gains do not translate into clear within-artist ranking gains. On
61,189 unequal-label same-artist pairs from 1,856 validation artists, metadata
and combined accuracy are 55.38% and 54.94%. On 12,629 same-artist/same-album pairs,
they are 50.00% and 52.14%. Predicted ties receive half credit; equal-label pairs
are excluded. Bootstrap intervals for the gains include zero. These predictors
were trained on absolute scores, not a pairwise objective.

## Remaining work

All 60 stratified training preview URLs checked downloaded and decoded. A
six-clip local pilot successfully extracted frozen MERT-v1-95M representations
[2] using mono 24 kHz audio and six five-second windows per preview. The model
has 12 transformer layers with 768-dimensional states. We cache means across
time for 13 hidden-state outputs per window, retaining layer and coarse temporal
choices. Local mean inference was approximately 0.92 seconds per 30-second clip;
this does not establish full-dataset availability or AWS throughput.

A 12-clip AWS SageMaker T4 benchmark completed successfully using an existing
SageMaker quota while EC2 GPU approval remained pending. Float16 batches of eight
windows processed 12 clips in 0.955 seconds, with minimum cosine similarity
0.999775 against float32. AWS reported 370 billable seconds (about $0.076 compute).
Measured throughput projects 1.435 hours for development inference, excluding
downloads, setup, failures, and storage; this initial benchmark did not establish whole-cohort availability.
A further 1,000-track coverage pilot produced 994 usable features; six previews
fell outside the current 30-second policy. All 63 checkpoint shards verified.
Total worker time of 232.6 seconds projects approximately 4.2 hours for the
development set, including observed download/preprocessing overhead. Full
development extraction subsequently completed with 64,662 usable features out of
64,942 attempts (99.57%; 53,380 training and 11,282 validation). Failures comprise
277 audio-policy/waveform cases and three HTTP 404s. Observed duplicate preview
bytes do not cross training and validation. The first eight-family head
comparison has launched; binary-cache validation and predictive results are
pending. We compare audio-only and metadata-plus-audio models on common cohorts. Learnable layer weighting and temporal pooling will
be evaluated against simple averaging. MERT remains frozen initially.

We will also review lyric alignment before semantic text encoding and test a
same-artist pairwise objective comparing predicted score differences with label
differences, with a same-album sensitivity analysis. Final model choices and
cohort rules will be fixed before scoring the test partition. Neither these
comparisons nor follower controls establish causality or remove all reputation
information. MERT pretraining overlap with these artists/recordings is unknown.

## References

[1] Martín-Gutiérrez, D., Hernández-Peñaloza, G., Belmonte-Hernández, A., and
Álvarez, F. *SpotGenTrack Popularity Dataset*, version 1, 2019.
https://doi.org/10.17632/4m2x4zngny.1

[2] Li, Y., et al. *MERT: Acoustic Music Understanding Model with Large-Scale
Self-supervised Training*, 2023. https://arxiv.org/abs/2306.00107.
Checkpoint: https://huggingface.co/m-a-p/MERT-v1-95M,
revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`.

## AI assistance disclosure — retain in the course-required location

Codex assisted with data-processing code, model implementation and execution,
diagnostics, extraction benchmarking, and preparation of this draft. The team
must verify the methods, results, citations, and interpretation and confirm
each member's contributions before submission.
