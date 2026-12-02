# ENCORE experiment and decision log

Consolidated November 6, 2026 from saved artifacts. This is an ordered research
record, not a transcript of every terminal command. The [README](../README.md)
contains current interpretation; aggregate configurations, attempted settings,
learning curves and uncertainty are in [results/](../results/). Full per-track
predictions/checkpoints and original AWS receipts remain in private local/S3
archives. All predictive evaluations below use validation; the test is unscored.

## 1. Research scope and proposal review

Reviewed the original proposal and course requirements. Defined the target as
historical Spotify popularity rather than future streams. Retained observed
followers as a reputation proxy, excluded target-derived artist popularity, and
used release year because collection time/true song age is unverified.

The proposal's MERT, semantic lyrics, attention/gated residual fusion and optional
follower adversary were plans, not claims of completed implementation. Main
comparison: metadata, content, and their combination, with held-out artists.
Within-artist comparisons provide a complementary predictive control.

## 2. Original-data audit

Reproduced 101,939 tracks, 56,129 artists and 75,511 albums; 77,845 single-artist
tracks and 24,094 collaborations. Artist credits and albums matched the source
tables. There were 12,553 artists with at least two single-artist songs, covering
56,807 tracks; same-artist/same-album multi-song groups covered 27,516 tracks.
Collaboration links create a 34,045-track giant component, motivating the simpler
single-artist main cohort. Repeated recording candidates and missing sentinels
were recorded. Source: [cohort/raw audit summary](../results/cohort.json).

## 3. Cohort preparation and notebook 01

Joined tables by actual artist/album IDs. Applied the documented artist + preview
asset + normalized title + exact duration duplicate rule, removing 1,547 releases.
Selected representatives by ID, not popularity or content completeness. Linked
artists sharing previews before deduplication, froze seed-230 component splits,
and retained 76,298 songs. Training/validation/test: 53,626 / 11,316 / 11,356.
Overlap checks passed. Masked invalid/missing lyric values and recorded availability.
No learned transformation was fit at preparation. Built executed EDA notebook 01.

## 4. Original metadata baselines and notebook 02

Run: `metadata_baselines_v1`. Fitted training-only numeric transforms and genre
vocabulary. Compared training median/mean, ridge, histogram boosted trees and MLP;
three preset settings per learned family. Validation MAE: median 13.035, mean
13.062, ridge 9.497, tree 9.025, MLP 8.833. Selected metadata MLP: 128/64, dropout
0.2, AdamW lr 0.0003 / weight decay 0.001. Seeds 230/231/232: 8.833/8.821/8.845.
Saved/reloaded models and verified predictions/hashes/membership. Built notebook 02.

Evidence: [settings, tuning, curves, seed metrics and paired bootstrap](../results/metadata_baselines_v1/).

## 5. Original supplied-content experiment and notebook 03

Run: `content_baselines_v1`. Reused metadata encoding, joined 207 low-level audio
statistics, added 13 Spotify descriptors and six supplied lyric statistics. Used
signed-log/train-only median/scaling and availability flags. Trained six neural
families with three preset settings each; repeated selected settings across seeds.
No transformer audio or semantic text representations were used in this stage.

Validation MAE: audio 11.332; lyric statistics 11.903; content 11.012; metadata +
availability 8.736; metadata + audio 8.455; metadata + audio + lyric statistics
8.424. Combined gain over metadata: 0.408, paired interval [0.204, 0.625]. Added
lyric gain over metadata/audio: 0.031, interval [-0.030, 0.093]. Complete-summary
and non-shared-lyric sensitivity comparisons were saved. Built notebook 03.

Evidence: [content artifacts](../results/content_baselines_v1/),
[shared-lyric sensitivity](../results/quality/content_shared_lyric_sensitivity.csv).

## 6. Audio/lyric feasibility and follower ablation

Sixty stratified training previews downloaded/decoded; none nearly silent or
byte-identical within the sample. Heuristic 150-text language sample was
multilingual (91 English, 20 Spanish, other languages); not a population estimate.
Repeated-text auditing flagged potential lyric alignment problems, including
spoken-word chapters. No language/alignment rule changed the locked cohort.

Run `follower_ablation_v1` retrained feature subsets. MAE: followers only 10.856;
followers/year 10.207; genres/year without followers 9.386; full metadata 8.833.
Three-seed results and paired artist uncertainty were saved. The follower-only
error-reduction ratio is not variance explained or a causal contribution.

Evidence: [quality summaries](../results/quality/),
[follower settings/results](../results/follower_ablation_v1/).

## 7. Observed-value recovery sidecar

Checked matching excluded duplicate-release donors, requiring agreement and
recording donor IDs. Found four raw lyric texts and ten lyric-feature rows,
affecting 11 distinct retained tracks. Sidecar remains unapplied; text alignment
is not independently certified. A separate cleaned dataset covered none of our
missing development raw lyric texts. Extractor source was inspected, not assumed
compatible or used to regenerate original features. No model rerun or target
replacement resulted from this recovery pass.

Evidence: [recovery findings](../reports/missing_data_recovery_findings.md).

## 8. Original-model diagnostics and local MERT pilot / notebook 04

Reloaded original models, reproduced validation predictions, computed training
metrics, follower/genre/missingness subgroups, calibration bins and within-artist
ranking. Global content benefit was uneven; ranking improvement remained unclear.

Frozen six-clip MERT-v1-95M extraction succeeded on Apple MPS: about 0.92 seconds
inference per 30-second clip; CPU/MPS and repeat-input checks passed. The small
local end-to-end projection was roughly 20–30.5 development hours, not a measured
cloud duration. No MERT popularity predictor was trained at this stage. Built
notebook 04, which remains a record of this original-stage review.

Evidence: [original train/validation diagnostics](../results/development_diagnostics_v1/),
[local pilot review](../reports/current_model_review.md).

## 9. GPU reference benchmark — November 5

Run `aws_mert_sagemaker_v1`, SageMaker T4 in Oregon. Used existing SageMaker quota
rather than wait for EC2 GPU approval. Twelve clips, float32 reference versus
float16/batch-eight inference; minimum cosine 0.999775. Throughput 12.568 clips/s;
inference-only development projection 1.435 hours excluded downloads/setup.
AWS billed 370 seconds, estimated compute $0.07564. Result/archive identity and
all clip caches were verified. No popularity training in this stage.

Evidence: [benchmark findings](../reports/aws_mert_benchmark_findings.md).

## 10. Streaming worker, resume support and coverage pilot — November 5

Implemented bounded download/decode, six-window extraction, 16-track shards,
hash-bearing receipts, upload-before-commit and continuation manifests. Kept model
parameters frozen. Local concurrent BytesIO MP3 decoding crashed; switched to
file-backed temporary decoding and reproduced reference embeddings (cosine above
0.99999998). Verified deliberate missing-URL handling and zero repeated inference
on committed local restarts. Tested resume manifests with/without explicit retries.

Run `aws_mert_stream_pilot_v1`: 1,000 development songs chosen by deterministic
ID hash, without filtering by labels or URL success. Result: 994 successful,
six outside the duration policy; 63 shards verified. Worker 232.6 seconds;
projection ~4.2 hours for full development including observed download/preprocessing.
AWS billed 569 seconds, estimated compute $0.11633.

Evidence: [pilot findings](../reports/mert_stream_pilot_findings.md),
[streaming design](../reports/mert_streaming_plan.md).

## 11. Full development extraction — November 5

Job `encore-mert-benchmark-stream-full-v1` launched about 5:17 PM Pacific and
completed **9:27 PM Pacific**. All 64,942 development IDs attempted; 64,662 usable
features, 280 failures, 4,059 committed shards. Training successes/failures:
53,380/246; validation 11,282/34. Failures: 273 outside the 30-second policy,
four invalid waveforms, three HTTP 404s. No imputed audio or silent track removal.

Worker 14,464 seconds; AWS billed 14,921 seconds, estimated compute $3.05052.
Actual audio-byte hash auditing found 66 duplicate groups/134 tracks, including
13 cross-artist groups and no train/validation group crossing. Receipt identity,
ordered membership and counts verified locally; binary verification followed in
the head job. Preserved the locked cohort and added preview-dedup sensitivity.

Evidence: [coverage audit snapshot](../results/mert_coverage.json).

## 12. Full-cache validation and eight MERT head families — November 5

Job `encore-mert-benchmark-heads-v1` submitted about 10:27 PM Pacific; AWS resource
TrainingStartTime 10:31:25 PM; completed **10:40:55 PM**. Cached inputs were staged
under the execution role's already-approved input prefix; no role-policy expansion.
The two-hour runtime limit was a cap, not an observed runtime estimate.

Verified all 4,059 binary shard hashes, shapes, dtype, finite values, window
offsets, exact IDs/coverage and cross-split audio-byte separation before training.
Fitted per-layer/dimension normalization on successful training windows only.
All eight one-seed families completed: metadata; metadata/MERT availability;
original combined summaries; summaries/MERT availability; fixed MERT;
metadata/fixed MERT; metadata/learned MERT; summaries/learned MERT.

MERT remained frozen. Only MLPs and applicable layer/window pooling were trained,
using the prespecified AdamW/MSE/early-stop recipe. Checkpoints were saved/reloaded
with matching validation predictions; each completed family was uploaded.

Validation MAE: metadata 8.826; summaries 8.426; fixed MERT 11.107;
metadata/fixed MERT 8.450; metadata/learned MERT 8.451; summaries/learned MERT 8.361.
Metadata + fixed MERT gain over metadata: 0.376 [0.129, 0.641]. Learned versus
fixed pooling: -0.001 [-0.081, 0.066]. Summaries + learned MERT gain over summaries:
0.065 [-0.066, 0.188]. Availability-only controls do not explain the metadata/MERT
gain. Train/validation gap and unequal model capacities remain relevant.

Worker cache-validation/training time 235.9 seconds; AWS billed 570 seconds,
estimated compute $0.11653. Peak CUDA allocation 10.03 GiB. All managed compute
stopped automatically. Four-job total estimated compute **$3.35902**, before
credits and excluding storage/requests/logs; private artifacts still persist.

## 13. Independent result import and partner handoff — November 6

Downloaded the 11.8 MiB head result bundle and AWS receipt. Verified job/input
configuration, exact prediction IDs/artists/splits/labels/masks, all four metrics,
checkpoint provenance and strict parameter structures. Recomputed paired
artist-bootstrap, common-observed-audio and preview-byte-dedup sensitivities,
and same-artist/same-album ranking. Test scoring remained disabled.

Created a current README, this ordered log, a reproducibility/artifact guide,
dependency records and Git exclusions. Exported small aggregate artifacts,
including original tuning/epoch logs, with source paths/SHA-256 values. No raw
lyrics/audio, per-track predictions or model binaries were added to `results/`.
No GitHub repository was created or published by this work.

Evidence: [MERT metrics and diagnostics](../results/aws_mert_heads_v1/),
[snapshot integrity index](../results/artifact_index.json),
[compute log](../results/aws_compute_log.json).

## Still proposed or incomplete

Semantic lyric encoding; certified lyric alignment/language rules; multi-seed
matched MERT/non-MERT confirmation; explicit same-artist pairwise-loss training; grouped out-of-fold
metadata residual learning; gated residual fusion; follower adversary; collaboration
analysis; comprehensive recording fingerprinting; final model lock/test feature
acquisition/test evaluation; team-reviewed milestone/final report and poster.
None of these should be presented as completed just because it appeared in the
proposal or an earlier plan. All documented intervals remain exploratory validation
comparisons, not causal effects or final held-out test evidence.

## 14. GitHub publication — November 6

Published code, notebooks, tests, reports and aggregate results to
[skoi123/CS230_ENCORE](https://github.com/skoi123/CS230_ENCORE), initial project
upload commit `e7ceaa9`. Raw datasets, audio, weights, private run archives and
credentials remain excluded. Local workspace is linked to the repository.

## 15. Depth and regularization follow-up — November 6

Prespecified 13 combined-input head configurations × seeds 230/231/232: original
128/64; stronger dropout, stronger weight decay and both; smaller 64/32; wider
256/128; three-layer 128/128/64 and 256/128/64; five-hidden-layer residual width128,
with stronger-regularization versions of the larger/deeper heads. Inputs, cache,
MERT pooling, normalization and baseline optimizer/loss/stopping protocol are held
fixed. Wider shallow/deep heads are within 1.1% of total parameter count; narrow
shallow/deep within 4%. Residual normalization/initialization also vary.

Nine focused tests passed. The worker verified all 4,059 original binary shards,
original reference identities and checkpoint predictions. The retrained seed-230
baseline reproduced original predictions exactly. All 39 fits completed, each
saved/reloaded with matching validation predictions. Independent import checked
all checkpoint identities/structures, memberships and four metrics. It recomputed
paired artist uncertainty, common-subset sensitivities and within-artist ranking.

Stronger weight decay had the lowest seed-230 validation MAE, 8.3329 versus
8.3608, but the gain interval [-0.0081, 0.0715] includes zero. Three-seed mean
MAE is 8.3558 versus baseline 8.3613, a gain of only 0.0055. Higher dropout reduced
the average gap from 1.4616 to 1.2640 without improving mean validation MAE
(8.3625). All deeper models had higher average validation MAE in this grid.
Keep the original two-layer head as reference; stronger weight decay remains an
exploratory candidate. No final-test or new incremental-MERT claim is established.

Job `encore-mert-benchmark-regularization-v1` completed at 12:02 PM Pacific,
November 6. Worker elapsed 2,141.7 seconds; AWS billed 2,476 seconds, estimated
compute $0.5062. Five-job cumulative compute is $3.8652 before credits/ancillary
costs. Compute ended automatically. All trial configurations, curves and metrics
are retained; the aggregate snapshot now contains 102 artifacts.

Evidence: [follow-up report](../reports/depth_regularization_findings.md),
[configuration summary](../results/aws_mert_regularization_v1/configuration_summary.csv),
[paired comparisons](../results/aws_mert_regularization_v1/paired_bootstrap.json).

## 16. Artist-grouped data-size study — November 6

Completed and verified18 fits using one fixed, label-independent nested component
draw: 13,399 / 26,495 / 53,626 training tracks, with validation held fixed at
11,316 tracks. Refit metadata/content preprocessing and target/MERT statistics
on each training subset. Metadata dimensions735/1080/1374 reflect vocabulary
growth. Compared metadata and combined MERT pipelines at each size, seeds230/231/232.
Combined mean validation MAE9.013/8.674/8.361; metadata9.308/9.008/8.825. Full-size
seed-230 predictions reproduced originals exactly. Validation metrics, memberships
and all18 checkpoint structures were independently verified; training metrics
are reported by the worker. One group draw limits generalization of the scaling trend.
AWS billed801 seconds (~$0.1638); completed-job compute total ~$4.0290, excluding
credits/ancillary costs and the not-yet-verified next job. Test remains untouched.

## 17. Lyric audit and encoder pilot — November 6

Audited55,339 present development texts, without target-based rules. Training-only
review found clear lyric/title mismatches among heuristic risk flags. Froze a
conservative availability rule using Unicode letter/character counts, training
title diversity, chapter-like titles and corruption/markup flags;34,468 training
and7,773 validation texts meet it. No tracks removed. Broad-text ablation and
matched availability controls remain planned; flags are not ground-truth errors.
Pinned multilingual MiniLM revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 and
verified weights. Eight-training-excerpt CPU pilot produced384-dimensional vectors
with117,653,760 frozen parameters, no trainable parameters, and zero batch-padding
difference. Whole-lyric throughput/predictive performance is not established by it.

## 18. Semantic extraction submitted — November 6

Job `encore-mert-benchmark-semantic-lyrics-v1` submitted using existing scoped
permissions and a one-hour limit. Inputs contain development texts/IDs/quality
flags, not popularity targets or test tracks. Tokenizer-defined128-token chunks,
max16 uniformly selected chunks, length-weighted pooled normalized vectors; caps
are recorded. Results have not been imported/verified at this progress snapshot.
Semantic predictors, within-artist pairwise-loss models and structured fusion
comparisons are still pending; no predictive gains are claimed for these parts.

## 19. Semantic/fusion/pairwise implementation — November 6

Implemented frozen semantic concatenation, three-branch gated fusion, and
artist-uniform matched-pair training with pointwise, difference and joint losses.
There are11 global-score families and3 matched content-only objective families,
each planned for three seeds. Main and broad lyric branches share normalization
fitted on low-risk training lyrics; availability-matched controls retain the same
flags. Pair-only models have no global MAE because their absolute intercept is
unidentified. All within-artist rankings use unclipped scores and explicit ties.

Added extraction verification covering all shards and every text/vector mapping,
and a fitting-result importer that recomputes train/validation and ranking metrics,
checks checkpoint structures and reference reproduction, and performs paired
artist bootstraps. Thirteen relevant unit tests and all14 families' finite
forward/backward checks pass. These are implementation checks, not fitted results.

At3:32 p.m. Pacific, AWS still reports the prerequisite extraction as InProgress /
Pending, waiting for capacity; no extraction logs or verified embeddings are
available yet. The fitting builder intentionally requires verified extraction.
No fitting job has launched. See `reports/multimodal_study_plan.md`; test remains
untouched and completed-job compute total remains about$4.029 before ancillary costs.
