# ENCORE: current architectures, performance and MERT pilot

This review describes saved models and a completed six-clip extraction pilot.
Training has 53,626 tracks from 23,517 artists; validation has 11,316 tracks from
5,036 different artists. The 11,356-track test partition remains unscored.
All model comparisons here are development results selected on validation.

## Current popularity-model architecture

The current neural predictors are feed-forward MLPs. Selected feature groups are
concatenated into one vector, followed by two linear layers with ReLU and dropout,
then a single linear output. The standardized prediction is rescaled to popularity
and clipped to [0,100] for evaluation. No attention, gated fusion or explicit
residual-learning component is implemented in these predictors yet.

| Model | Input → hidden → output dimensions | Dropout | Trainable parameters |
| --- | --- | ---: | ---: |
| Metadata | 1,374 → 128 → 64 → 1 | 0.20 | 184,321 |
| Audio summaries | 221 → 256 → 128 → 1 | 0.20 | 89,857 |
| Lyric statistics | 7 → 256 → 128 → 1 | 0.20 | 35,073 |
| Audio + lyric statistics | 228 → 128 → 64 → 1 | 0.10 | 37,633 |
| Metadata + availability | 1,376 → 128 → 64 → 1 | 0.20 | 184,577 |
| Metadata + audio | 1,595 → 128 → 64 → 1 | 0.20 | 212,609 |
| Metadata + audio + lyric statistics | 1,602 → 128 → 64 → 1 | 0.20 | 213,505 |

Metadata is log followers, release year, 1,368 genre indicators and four metadata
flags. Audio is 13 Spotify descriptors and 207 supplied summaries; lyrics are six
stylometric statistics. Input counts include the applicable content-availability
flags. MERT features are not inputs to these trained popularity models.

Models use AdamW and MSE on training-standardized targets, batch size 512, up to
60 epochs and validation-MAE early stopping (patience 8), restoring the best
checkpoint. Three preset configurations were tried per family. Selected metadata
and combined models use learning rate 0.0003 and weight decay 0.001. The best
combined checkpoint is epoch 7. Inputs and parameter counts differ between models;
this is not a fully capacity-matched architecture study. Ridge regression and
histogram gradient boosting are additional non-neural comparators.

## Training versus held-out validation error

These are MAEs in original 0–100 popularity points, evaluated with dropout disabled
at each restored checkpoint. Smaller is better.

| Model | Training MAE | Validation MAE | Gap |
| --- | ---: | ---: | ---: |
| Training median | 13.421 | 13.035 | -0.387 |
| Metadata ridge | 8.989 | 9.497 | 0.508 |
| Metadata boosted tree | 8.418 | 9.025 | 0.608 |
| Metadata MLP | 7.831 | 8.833 | 1.001 |
| Audio only | 10.397 | 11.332 | 0.935 |
| Lyric statistics only | 11.654 | 11.903 | 0.249 |
| Audio + lyric statistics | 10.084 | 11.012 | 0.927 |
| Metadata + availability | 7.552 | 8.736 | 1.184 |
| Metadata + audio | 7.633 | 8.455 | 0.822 |
| Metadata + audio + lyric statistics | 7.556 | 8.424 | 0.868 |

The combined model has validation RMSE **10.668**, Spearman **0.728**, and
artist-macro MAE **8.431**. Its validation MAE gain over metadata is **0.408 points
(4.6%)**. There is a measurable training/validation gap. Early stopping limits
overfitting but does not prove that it is absent, and validation reuse can make
development comparisons optimistic. Test MAE/RMSE/correlation are unknown.

## Robustness findings

**Seed variation:** Combined MAE is 8.424, 8.401 and 8.418 at seeds 230/231/232.
The primary result remains seed 230. Metadata-only MAE is 8.833, 8.821 and 8.845.

**Paired artist bootstrap:** The combined-minus-metadata MAE improvement interval
is [0.204, 0.625] points from 2,000 paired resamples of validation artists. This
conditions on fitted/selected models and is not adjusted for validation selection.
The incremental lyric-statistic/availability improvement over metadata + audio is
only 0.031, with interval [-0.030, 0.093], so it remains uncertain.

**The gain is not uniform:** Lowest-follower-bin MAE improves from 9.889 to 8.348.
The subset with empty genre tags improves from 11.064 to 8.910. With genre tags
present, MAE changes from 8.273 to 8.303; in the highest follower bin it changes
from 9.310 to 9.417. These descriptive subgroups overlap and do not identify the
mechanism of improvement, but they suggest value when observed metadata is sparse.

**Missingness controls:** Metadata + availability has MAE 8.736, so missing-feature
indicators alone do not explain all the combined gain. On the common complete-
summary subset, metadata/combined MAEs are 8.717/8.493. On validation tracks without
normalized lyric text shared with training (including missing-text cases), they
are 9.017/8.769. Neither sensitivity subset is a newly trained clean cohort.

**Within-artist ranking is weak:** Existing absolute-score models were evaluated
on unordered same-artist pairs, excluding equal-label pairs and giving half credit
when predicted scores differ by no more than 0.0001 points.

| Comparison | Non-tied pairs | Eligible artists | Metadata accuracy | Combined accuracy |
| --- | ---: | ---: | ---: | ---: |
| Same artist | 61,189 | 1,856 | 55.38% | 54.94% |
| Same artist and album | 12,629 | 733 | 50.00% | 52.14% |

The combined-minus-metadata improvement interval is [-8.95, 7.20] percentage
points for pooled same-artist accuracy, and [-0.08, 5.36] points for same-album
accuracy. Artist-macro accuracy improvements are also uncertain. Metadata ties
all same-artist/same-album pairs because its inputs are identical there. These
results do not establish strong content-based discrimination within an artist;
lower overall MAE alone is not sufficient evidence for that stronger claim.
No pairwise-loss model has been trained yet.

**Calibration:** Binning by predicted score shows moderate deviations between mean
predicted and observed popularity. The combined model has mean actual-minus-
predicted error -0.122 points overall. Low-score and high-score bins are less
reliable; some upper bins contain only a handful of tracks. No calibration fit
or postprocessing beyond range clipping was selected on these diagnostics.

## MERT extraction pilot

The [official MERT-v1-95M checkpoint](https://huggingface.co/m-a-p/MERT-v1-95M)
was pinned to revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`. It has
94,371,712 frozen parameters, a convolutional audio front end and 12 transformer
layers with 768-dimensional hidden states. Each cached preview was decoded to
mono, resampled from 44.1 kHz to 24 kHz and processed in six independent five-second
windows. Features include 13 layer means per window and final-layer time frames.
No popularity labels were used and no MERT popularity predictor was fitted.

All six training clips extracted successfully. Strict loading matched all weights,
including native legacy weight-normalization migration. CPU/MPS layer-mean cosine
similarity exceeded 0.99999999999; the largest difference was approximately 0.000004.
Repeated inference matched exactly in the pilot, and finite/cache-roundtrip checks
passed. The environment is isolated from the baseline environment.

| Measurement | Result |
| --- | ---: |
| Warm CPU inference for one 5s window | 0.260 s |
| Warm Apple GPU inference for one 5s window | 0.143 s |
| Mean GPU inference per complete 30s clip | 0.921 s |
| Median cached end-to-end extraction per clip | 1.116 s |
| Mean cached end-to-end extraction per clip | 1.691 s |
| Observed process peak RSS | 0.855 GiB |
| Maximum sampled MPS driver allocation | 1.079 GiB |

RSS and GPU driver allocations overlap on unified memory and must not be added.
These are sampled observations, not guaranteed instantaneous peak measurements.

For the 64,942 training/validation tracks, sequential extraction extrapolates to
about **20–30.5 hours** at observed median/mean cached-pipeline times, excluding
downloads, failures, thermal changes and full-run overhead. This is a six-clip
local extrapolation, not a promise or a cloud/GPU throughput benchmark. Batching
and alternate hardware have not been benchmarked. Full extraction was not launched.

Across all 76,298 tracks, uncompressed float16 cache estimates are **8.5 GiB** for
13 layer means in each of six segments, versus **244.9 GiB** for final-layer time
frames. One float32 768-dimensional vector per track is about **223.5 MiB**, but
discards layer/temporal options. Segment/layer means are a practical next cache to
investigate for learnable layer weighting and coarse temporal pooling. Actual
compressed sizes depend on values and storage format.

MERT extraction is feasible on this machine, but its predictive benefit is unknown.
Its pretraining artists/recordings have not been checked against this dataset;
the supervised artist split does not guarantee artist-disjoint pretraining.

## Artifacts and checks

Start with `notebooks/04_mert_pilot_and_model_review.ipynb`. Saved diagnostics are in
`runs/development_diagnostics_v1/`; sample embeddings and timings are in
`runs/mert_pilot_v1/`. The original model artifacts and cohort were not changed.
Thirteen focused unit tests passed. Saved-model predictions were reproduced;
split/source hashes, embedding hashes and cache shapes were checked. Figures
were visually reviewed.

Next scientific work: train a head on MERT representations under a documented
extraction/cohort policy, test a within-artist objective, and address lyric
alignment before semantic embedding experiments. Final test evaluation follows
locked model choices. Codex assisted with code, extraction, diagnostics and this
working review; the team should verify methods and own final interpretation.
