# Semantic lyrics, fusion and within-artist study

Status on November 6, 2026: implementation and local checks completed; training
has **not launched**. The prerequisite semantic extraction job is queued in AWS
with `TrainingJobStatus=InProgress`, `SecondaryStatus=Pending` and message
`Training job waiting for capacity`. No predictive result is available from this
study. The earlier completed studies remain the current evidence.

## Fixed data and feature policy

Retain all 53,626 training and 11,316 validation tracks in the existing artist-
disjoint development partition. Do not access test features or labels. Use the
existing training-only metadata/content encoders and frozen MERT cache. Validate
semantic extraction against reviewed job configuration, input and model hashes,
all shards, and every exact-text-to-track vector mapping before use.

The 384-dimensional multilingual lyric vectors come from the frozen encoder
specified in [the progress snapshot](research_progress.md). The main lyric branch
masks high-risk text, retaining 34,468 training and 7,773 validation texts; the
broad sensitivity branch uses every present text. Fit lyric mean/standard
deviation on low-risk training vectors only, use that common basis in both
branches, clip normalized features to +/-10, and zero absent branch features.

Provide **the same three availability indicators** (MERT, low-risk lyrics, any
lyrics) to matched comparison models, including controls that receive no semantic
vectors. Neither missing lyric data nor risky text removes a song from evaluation.
The risk policy was fixed without popularity targets; it is heuristic and does
not certify which lyrics are correct. Report a validation sensitivity excluding
texts whose normalized hash appears in training.

## Eleven global-score families

Each family uses seeds 230, 231 and 232; seed230 is the primary comparison and
other seeds measure initialization/shuffle stability. This is exploratory model
selection on validation, not an unbiased final performance estimate.

| Family | Purpose |
|---|---|
| Metadata reference | Reproduce the earlier metadata MLP |
| Metadata + flags | Availability-matched control for semantic lyrics |
| Metadata + lyrics | Test semantic text beyond metadata and flags |
| Metadata + MERT reference | Reproduce the earlier learned-pooling model |
| Metadata + MERT + flags | Availability-matched audio/metadata control |
| Metadata + MERT + lyrics, concatenation | Test semantic text beyond audio/metadata |
| Metadata + MERT + lyrics, gates | Compare one structured fusion with concatenation |
| Original summaries + MERT reference | Reproduce the existing combined reference |
| Original summaries + MERT + flags | Availability-matched combined control |
| Original summaries + MERT + main lyrics | Test text beyond original combined features |
| Original summaries + MERT + broad lyrics | Sensitivity to the conservative text mask |

Concatenation uses two hidden layers, 128 and64, ReLU, dropout0.2. Gated fusion
projects metadata, pooled MERT and semantic text separately to128 dimensions,
applies a learned three-way softmax gate to their concatenated projections and
availability flags, and scores their weighted sum through64 hidden units. Missing
modalities receive zero gate weight, and metadata is always present. The fusion
models differ in parameter count; report counts rather than claiming a capacity-
matched comparison. Gates do not identify causal contributions or enforce
metadata residuals.

Use the prior fixed AdamW configuration (learning rate0.0003, weight decay0.001),
training-standardized MSE, batch512, at most60 epochs, validation-MAE early stopping
with patience8 and minimum improvement0.005. Restore the actual best checkpoint.
Clip global-score predictions to[0,100]. Save train and validation predictions to
independently recompute MAE, RMSE, Spearman and artist-macro MAE. Require seed230
reference predictions to reproduce earlier results within1e-4 before accepting
new findings. Use paired artist bootstrap intervals for incremental comparisons.

## Three matched within-artist objectives

Use the same content-only network: learned MERT pooling plus semantic lyrics and
availability flags, followed by128/64 hidden units. No follower count, genre,
artist ID or other metadata is fed to these models. For each seed, the three
objectives start with identical weights, use the same pairs, and take the same
number of forward passes per training batch.

Sample an eligible training artist uniformly, then two distinct songs uniformly.
Draw53,626 pairs per epoch. Target ties remain in MSE training. Compare:

1. Pointwise: average squared error of the two individual song scores.
2. Pairwise: squared error of the predicted versus observed score difference.
3. Joint: pointwise loss plus pairwise loss with fixed weight1.

All three use validation artist-macro ranking accuracy for checkpoint selection,
patience8, minimum improvement0.0002, and at most60 epochs. All70,200 possible
same-artist validation pairs are evaluated;9,011 equal-target pairs are excluded
from ranking. A predicted score difference within1e-4 is a tie and earns half
credit. Score differences and ranking use **unclipped** predictions, so clipping
cannot create or destroy ranking ties. Report pairwise and artist-macro accuracy,
difference MAE/RMSE, and same-album, both-modalities-observed, and no-training-
shared-text sensitivities. Bootstrap held-out artists with competing predictions
paired.

The pure pairwise model has an unidentified absolute intercept; do not report a
global popularity MAE for it. A shared additive artist intercept cancels in score
differences. This is predictive artist control, not causal identification, and
content can still encode artist identity or reputation.

## Execution and validation

The preparation script refuses to build a cloud package until semantic extraction
has passed the importer. Planned fitting is42 runs (14 families x3 seeds) on one
T4 with a90-minute runtime limit, an estimated runtime-compute ceiling of$1.104
at the previously recorded rate. The internal worker has an80-minute limit.
This fits the existing$10 authorization alongside completed compute of about
$4.029 and the prerequisite extraction's one-hour runtime bound. Storage,
requests and logs are additional; these runtime bounds are not an account-wide
spending cap. The existing scoped role remains unchanged.

Local checks cover missing-modality invariance (including arbitrary/NaN padding),
zero gates for missing branches, artist-disjoint sampling, distinct/reproducible
pairs, additive-shift invariance and gradients of pairwise loss, target/prediction
tie handling, shard corruption, incorrect vector mappings, cross-partition artist
overlap, and all14 model families' finite forward/backward passes. These checks
are not a completed GPU fit or evidence of better popularity predictions.

Implementation: `scripts/multimodal_models.py`, `scripts/artist_pairs.py`,
`scripts/semantic_artifacts.py`, and the corresponding builders, workers and
importers under `scripts/aws/`.
