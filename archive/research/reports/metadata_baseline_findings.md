# ENCORE metadata baseline findings

These are validation results from `metadata_baselines_v1`, using the locked
`single_artist_v1` cohort. Test labels have not been evaluated.

## Comparison

All methods use the same 11,316 validation tracks from 5,036 artists absent from
training. Learned models use only log followers, release year and genre indicators.
Preprocessing is fitted on the 53,626 training tracks. Artist popularity, identifiers,
names and playlists are excluded from model inputs.

| Model | MAE | RMSE | Spearman | Artist-macro MAE |
| --- | ---: | ---: | ---: | ---: |
| Training median | 13.035 | 16.405 | Undefined | 12.064 |
| Training mean | 13.062 | 16.387 | Undefined | 11.970 |
| Metadata ridge | 9.497 | 11.947 | 0.660 | 9.257 |
| Metadata boosted tree | 9.025 | 11.327 | 0.692 | 9.205 |
| Metadata MLP | **8.833** | **11.235** | **0.700** | **8.851** |

All errors are popularity points on the original 0–100 scale. Constant predictions
have undefined Spearman correlation. Artist-macro MAE weights each artist equally.

The MLP reduces validation MAE by **4.202 points (32.2%)** relative to the training
median. Its gain over the tree is **0.193 points**. Thus the content models face a
meaningful metadata benchmark; beating a constant predictor alone would not answer
the research question.

## Selection and reproducibility

Three preset configurations were evaluated per learned family, minimizing validation
track MAE. The genre vocabulary requires at least five distinct training artists:
1,368 genre indicators plus two numeric inputs and four missing/rare flags yield
1,374 encoded features. No vocabulary or scaling is fitted on validation data.

- Ridge: selected regularization alpha 10 from 1, 10, 100.
- Tree: histogram gradient boosting, 200 iterations, learning rate 0.08, 31 leaves,
  minimum leaf size 50, L2 regularization 10, feature fraction 0.5. Its internal
  random-row early stopping is disabled.
- MLP: 128/64 hidden units, ReLU, dropout 0.2, AdamW at learning rate 0.0003 and
  weight decay 0.001; 184,321 trainable parameters. It minimizes MSE on training-
  standardized labels, with batch size 512. The best primary checkpoint is epoch
  12, from 20 epochs run (maximum 60; validation-MAE patience 8).
- Every model's predictions are clipped to [0,100] before selection and scoring.

The selected MLP configuration was repeated at seeds 230, 231 and 232, producing
validation MAE **8.833, 8.821 and 8.845**. The primary result remains seed 230;
the best seed was not substituted. The mean is approximately **8.833**, with
sample standard deviation **0.012**. Each run restores its own validation-selected
checkpoint, so the stability estimate includes that checkpoint-selection procedure.

The run stores all tried settings, learning curves, model checkpoints, preprocessing,
training IDs, validation predictions, versions, code/data hashes and the split hash.
Saved models were reloaded and their validation predictions reproduced. The results
notebook independently verifies artifact hashes, split membership, artist separation
and metrics recomputed from saved predictions.

## Paired uncertainty and error analysis

A paired bootstrap resamples validation artists 2,000 times, keeping each artist's
tracks together. For MLP versus tree, the MAE improvement interval is **[0.076,
0.312]** points. For MLP versus the training median it is **[3.404, 5.164]** points.
These are exploratory validation intervals, conditional on the selected models.
They do not adjust for tuning on this validation set and do not substitute for a
locked test comparison.

Follower bins are defined by training-track quantiles. The lowest-follower bin has
MLP MAE **9.889**, compared with **8.229** in the fourth bin. The highest-follower
bin has MAE **9.310**. Error therefore varies across observed reputation levels.
The MLP's primary training MAE is **7.831** versus validation **8.833**; this gap
motivates retaining regularization and early stopping in later content models.

## What remains unknown

These results do not show whether audio or lyrics add value: no content model was
trained in this experiment. The next comparison should train content-only and
combined models on the same cohort, with common validation tracks and documented
missing-modality handling. Keep the MLP and tree as metadata comparators.

We have the local data needed for this next precomputed-feature experiment. MERT
still requires a preview download/decoding feasibility check. Semantic lyric models
still require text/language-quality checks. Contemporaneous followers, unknown
collection timing, unverified duplicate recordings and the all-language population
remain limitations. Held-out artists are not necessarily newly established artists.

## AI assistance record

Codex assisted with baseline code, tests, training runs, artifact verification,
notebook construction and exploratory summaries. The team should inspect methods,
interpret results and author the report's conclusions.
