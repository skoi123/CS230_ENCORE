# MERT head depth and regularization study

## Prespecified design

This follow-up addresses the original best combined model's train MAE 6.833 and
validation MAE 8.361. That gap is consistent with limited generalization, but it
is not alone proof of a particular overfitting mechanism: held-out artists differ
from training artists, and optimization minimizes MSE while selection uses MAE.
Success means better held-out-artist validation performance, not merely a smaller gap.

All models use the exact original supplied-summary context (metadata + audio and
lyric statistics) and frozen MERT cache. Original training-fitted normalization
is reused unchanged. The same 53,626 training / 11,316 validation tracks remain;
no test feature extraction, fitting, selection or scoring occurs.

Thirteen configurations, each with seeds 230, 231, 232 (39 fits):

| Configuration | Hidden architecture | Dropout | AdamW weight decay | Parameters including pooling |
|---|---|---:|---:|---:|
| shallow_base | 128 → 64 | .20 | .001 | 410,511 |
| shallow_dropout40 | 128 → 64 | .40 | .001 | 410,511 |
| shallow_decay01 | 128 → 64 | .20 | .010 | 410,511 |
| shallow_both | 128 → 64 | .40 | .010 | 410,511 |
| shallow_small | 64 → 32 | .20 | .001 | 252,495 |
| shallow_wide | 256 → 128 | .20 | .001 | 738,831 |
| shallow_wide_regularized | 256 → 128 | .40 | .010 | 738,831 |
| deep_near_matched | 128 → 128 → 64 | .20 | .001 | 427,023 |
| deep_near_matched_regularized | 128 → 128 → 64 | .40 | .010 | 427,023 |
| deep_wide | 256 → 128 → 64 | .20 | .001 | 747,023 |
| deep_wide_regularized | 256 → 128 → 64 | .40 | .010 | 747,023 |
| residual128 | Stem 128 + two 2-layer residual blocks | .20 | .001 | 468,879 |
| residual128_regularized | Same residual network | .40 | .010 | 468,879 |

MLPs use ReLU/dropout after every hidden linear layer. Residual heads have five
hidden linear transformations: a stem and two width-128 blocks. Each block has
pre-layer normalization, linear/ReLU/dropout/linear/dropout and a skip addition;
its final linear weights/bias are zero initialized, so it starts as identity.
Residual changes include normalization/initialization as well as depth, so the
comparison cannot isolate depth alone. Wide shallow/deep heads differ in total
parameters by only 1.1%; narrow shallow/deep by about 4.0%.

Learned MERT layer/window pooling is identical across configurations. MERT's
94.4M parameters remain frozen. Only pooling and prediction heads are updated.
All models retain AdamW lr .0003, standardized-target MSE, batch512, max60 epochs,
validation-MAE stopping patience8/min_delta .005 and best-checkpoint restoration.
Weight decay applies through the same AdamW parameter treatment as the original.
No learning-rate search, input augmentation, changed loss or patience change is
mixed into this study. Stronger dropout/decay are factorized on the original head;
larger/deeper heads also have a combined-regularization condition.

Primary configuration is selected by lowest seed-230 validation MAE. Other seeds
assess stability and do not replace the primary seed. All individual/mean/SD
metrics, full evaluation-mode train/validation curves, chosen epochs and parameter
counts are saved. Conditional paired artist-bootstrap comparisons, observed-audio
and duplicate-preview sensitivities and descriptive within-artist ranking follow
verification. Repeated validation use and model selection make intervals exploratory;
these results will not be final test evidence.

## Implementation checks and execution

Three focused tests verify exact original-baseline state/output equivalence,
residual identity initialization and learning, and finite gradients/missing-audio
invariance across every configuration. The GPU worker must verify all original
binary cache shards, exact reference file hashes/membership, and reproduce original
checkpoint predictions before fitting. Retrained seed-230 baseline predictions
must also agree with the original within 0.0001 points. Each checkpoint is reloaded
and must reproduce validation predictions before being committed to cloud output.

Job `encore-mert-benchmark-regularization-v1`: one SageMaker T4 in Oregon, same
scoped role, cached inputs, max managed runtime 3,600 seconds, internal worker
budget 3,000 seconds. The runtime compute allowance is at most $0.736 plus ancillary
costs, within the existing $10 authorization and prior estimated compute $3.359.
No new role permission, persistent notebook, endpoint or MERT extraction is needed.

The results below supersede the initial execution-pending status. Architecture and
launch checks alone were not treated as evidence of predictive improvement.

## Verified results

All 39 prespecified fits completed. Exact source/input identities, checkpoint structures,
prediction membership and all four metrics were independently checked. No test scoring occurred.
The seed-230 baseline's largest prediction difference from the original is 0 points.

| Configuration | Parameters | Seed230 train MAE | Seed230 val MAE | Gap | Three-seed val mean ± sample SD |
|---|---:|---:|---:|---:|---:|
| `shallow_decay01` | 410,511 | 6.842 | 8.333 | 1.491 | 8.356 ± 0.023 |
| `shallow_wide_regularized` | 738,831 | 6.509 | 8.344 | 1.834 | 8.362 ± 0.021 |
| `shallow_both` | 410,511 | 6.617 | 8.360 | 1.743 | 8.366 ± 0.015 |
| `shallow_base` | 410,511 | 6.833 | 8.361 | 1.528 | 8.361 ± 0.008 |
| `residual128_regularized` | 468,879 | 7.347 | 8.364 | 1.017 | 8.367 ± 0.022 |
| `deep_wide` | 747,023 | 6.881 | 8.375 | 1.493 | 8.409 ± 0.037 |
| `shallow_small` | 252,495 | 7.412 | 8.378 | 0.966 | 8.379 ± 0.018 |
| `shallow_dropout40` | 410,511 | 7.401 | 8.380 | 0.979 | 8.363 ± 0.024 |
| `deep_wide_regularized` | 747,023 | 7.281 | 8.384 | 1.103 | 8.373 ± 0.011 |
| `deep_near_matched_regularized` | 427,023 | 6.892 | 8.394 | 1.502 | 8.431 ± 0.032 |
| `deep_near_matched` | 427,023 | 6.773 | 8.398 | 1.625 | 8.408 ± 0.013 |
| `residual128` | 468,879 | 6.651 | 8.400 | 1.749 | 8.441 ± 0.044 |
| `shallow_wide` | 738,831 | 6.459 | 8.409 | 1.950 | 8.395 ± 0.031 |

Primary selection: **`shallow_decay01`**, using only seed-230 validation MAE. The seed mean
is a stability summary, not a rule for choosing a different primary seed.

Its MAE improvement over the baseline is **0.0280**, conditional paired artist-bootstrap 95% interval **[-0.0081, 0.0715]**.
This interval does not establish a clear improvement over the baseline.

### What regularization changed

Doubling dropout reduced the **three-seed average gap from 1.462 to 1.264**,
but average validation MAE stayed essentially unchanged: **8.3613 versus 8.3625**.
Stronger weight decay improved the average by only **0.0055 points** and did not win in every seed.
The smaller head also reduced the gap while validating slightly worse. Stronger
regularization helped several larger models relative to their own unregularized
versions, without producing a clear gain over the original smaller head. No deeper
configuration had a lower three-seed mean MAE than the original head in this grid.

**Working recommendation:** keep the original two-layer head as the reference.
Retain weight decay 0.01 as a candidate/ablation, not a demonstrated replacement.
Do not increase depth solely to reduce training error or judge success by the gap.
This study holds the combined feature set fixed; it does not re-establish MERT's
incremental value after tuning equally strong non-MERT controls.

The grid is intentionally limited to one learning rate, two dropout rates and two
weight-decay settings; each model stops using the same validation protocol. These
experiments do not prove that all deeper architectures or all regularization schemes
would behave similarly. Residual normalization/initialization also change architecture.
Multiple configuration selection and repeated validation use are not accounted for
by the conditional intervals. Only a later locked test can support a final claim.

### Depth with similar parameter counts

| Reference → deeper model | Seed230 MAE improvement | Paired 95% interval |
|---|---:|---|
| `shallow_wide` → `deep_wide` | 0.0339 | [-0.0436, 0.1161] |
| `shallow_wide_regularized` → `deep_wide_regularized` | -0.0406 | [-0.1231, 0.0453] |

### Missing-audio and duplicate-preview sensitivity

| Scope | Configuration | Tracks | MAE | RMSE | Spearman | Artist-macro MAE |
|---|---|---:|---:|---:|---:|---:|
| all_validation | `shallow_base` | 11,316 | 8.361 | 10.577 | 0.732 | 8.315 |
| all_validation | `shallow_decay01` | 11,316 | 8.333 | 10.548 | 0.734 | 8.319 |
| observed_audio | `shallow_base` | 11,282 | 8.369 | 10.583 | 0.730 | 8.317 |
| observed_audio | `shallow_decay01` | 11,282 | 8.341 | 10.554 | 0.731 | 8.322 |
| unique_preview | `shallow_base` | 11,310 | 8.361 | 10.578 | 0.732 | 8.315 |
| unique_preview | `shallow_decay01` | 11,310 | 8.333 | 10.549 | 0.733 | 8.319 |

### Within-artist ranking

| Scope | Configuration | Pair accuracy | Artist-macro accuracy |
|---|---|---:|---:|
| same_artist | `shallow_base` | 54.96% | 54.15% |
| same_artist | `shallow_decay01` | 54.91% | 54.70% |
| same_artist_album | `shallow_base` | 52.64% | 51.94% |
| same_artist_album | `shallow_decay01` | 53.33% | 52.39% |

This ranking check evaluates absolute-score models; pairwise-loss training is still open.
Pairwise bootstrap intervals are in the result archive. A smaller train/validation
gap alone is not evidence of better held-out-artist prediction.

### Training curves and measured cost

![Evaluation-mode train and validation MAE](figures/depth_regularization_learning_curves.png)

AWS billed **2,476 seconds**, approximately **$0.5062** compute.
Cumulative measured-job compute estimate is **$3.8652**, before credits and excluding S3/requests/logs.
Compute stopped automatically. The runtime ceiling was one hour; it was not a duration forecast.

Aggregate results: [configuration summary](../results/aws_mert_regularization_v1/configuration_summary.csv),
[all train/validation metrics](../results/aws_mert_regularization_v1/verified_metrics.csv),
[settings](../results/aws_mert_regularization_v1/experiment_config.json),
[paired uncertainty](../results/aws_mert_regularization_v1/paired_bootstrap.json),
[epoch logs](../results/aws_mert_regularization_v1/learning_curves.json).
