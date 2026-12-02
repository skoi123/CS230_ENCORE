# Artist-grouped data-size learning curves

Completed and independently imported November 6, 2026. **No test scoring.**

## Question and design

Does additional labelled training data improve the current predictors? We used one
label-independent SHA-256 ordering of training artist/shared-preview components,
forming nested 25%, 50%, and 100% subsets. Validation stays fixed at 11,316 songs
from 5,036 artists absent from every training subset. Whole components stay together.

| Fraction | Tracks | Artists | Components | Metadata dimensions |
|---|---:|---:|---:|---:|
| 25% | 13,399 | 5,881 | 5,876 | 735 |
| 50% | 26,495 | 11,760 | 11,752 | 1,080 |
| 100% | 53,626 | 23,517 | 23,504 | 1,374 |

Metadata vocabulary/scaling and supplied-content imputation/scaling were refitted
on each subset. MERT layer/dimension statistics and target standardization were
also fitted only on that subset. Full-size metadata/content inputs reproduce the
existing matrices exactly. Full-size seed-230 metadata and combined-model
validation predictions reproduce the original with maximum absolute difference 0.

Both families use the original 128/64 ReLU/dropout0.2 recipe, AdamW lr0.0003,
weight decay0.001, MSE, batch512, max60 epochs and validation stopping patience8.
The combined family includes metadata, original supplied audio/lyric statistics,
learned frozen-MERT pooling and availability flags. It is not a pure MERT-only ablation.

## Verified validation results

Means ± sample standard deviations over initialization/shuffle seeds230/231/232.
The training-group draw is fixed; these are not three independently drawn datasets.

| Training tracks | Metadata MAE | Combined MERT MAE |
|---|---:|---:|
| 13,399 | 9.308 ± 0.023 | 9.013 ± 0.020 |
| 26,495 | 9.008 ± 0.008 | 8.674 ± 0.032 |
| 53,626 | 8.825 ± 0.001 | 8.361 ± 0.008 |

![Artist-grouped learning curve](figures/artist_learning_curve.png)

## Interpretation and limits

Both pipelines improve over the measured range. The combined pipeline improves
another 0.313 MAE points from half to full training data, so this experiment does
not show a plateau at 53,626 songs. More labelled artists may help this pipeline,
but the experiment does not guarantee improvement beyond the largest observed
size or establish data quantity as the only limitation.

Genre vocabulary and input parameter counts grow when preprocessing is refitted.
This measures the whole training pipeline, including improved metadata coverage,
rather than a fixed-vocabulary power-law experiment. Three model seeds do not
measure uncertainty across alternative training-group draws. All comparisons reuse
validation; conditional artist-bootstrap intervals are exploratory.

Validation metrics were recomputed from saved predictions. Training metrics are
reported by the verified worker; per-track training predictions were not exported.
All 18 checkpoint structures and cohort memberships were checked. The original
test partition was not used for selection or evaluation.

## Execution and artifacts

AWS billed 801 seconds (~$0.1638 compute before credits/ancillary costs).
Job `encore-mert-benchmark-learning-curve-v1` completed successfully.

[Summary](../results/artist_learning_curve_v1/size_summary.csv) ·
[Validation metrics](../results/artist_learning_curve_v1/verified_validation_metrics.csv) ·
[Paired uncertainty](../results/artist_learning_curve_v1/paired_size_bootstrap.json) ·
[Configuration](../results/artist_learning_curve_v1/experiment_config.json).
