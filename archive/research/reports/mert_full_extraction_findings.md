# Full development MERT extraction and first head experiment

## Extraction completed

`encore-mert-benchmark-stream-full-v1` completed at 9:27 PM Pacific on November 5,
2026. It attempted every one of the 64,942 locked development tracks; no test
track was requested. Frozen MERT-v1-95M produced features for **64,662 tracks
(99.57%)** in 4,059 committed shards.

| Partition | Attempted | Usable MERT | Missing |
|---|---:|---:|---:|
| Training | 53,626 | 53,380 | 246 |
| Validation | 11,316 | 11,282 | 34 |

Failures comprise 273 previews outside the six-full-five-second-window policy,
four invalid waveforms under that policy, and three HTTP 404 responses. Most
failures do not establish dead URLs. No content values have been fabricated.
Missing audio is represented by masked zero pooling and an availability flag.
Audio-available validation sensitivity will accompany the full-cohort comparison.

The worker elapsed time was 14,464 seconds (4.018 hours); AWS billed 14,921 seconds.
At the previously verified $0.736/hour rate, this is approximately **$3.051** in
compute. The two earlier GPU pilots plus full extraction total **$3.2425** in
estimated compute before credits. This excludes S3, requests and logs.

## Coverage and overlap audit

Local receipt/summary auditing verifies the pinned model revision, split and
extraction manifest identities, every attempted ID and 4,059 committed shard
descriptors. Binary shard hashes and shapes are checked by the next GPU job
before training; receipt verification alone is not binary verification.
Artifacts: `runs/aws_mert_full_v1/coverage_audit.json` and associated coverage and
duplicate-hash tables.

Observed audio-byte hashes identify 66 duplicate-preview groups spanning 134
tracks; 13 groups include different artists. **None crosses training and
validation.** This supports the existing shared-preview component split. An
identical preview does not prove identical full recordings. Keep the locked
cohort, report one-preview-per-hash validation sensitivity, and retain the
broader recording-deduplication limitation.

## First popularity-head comparison launched

Job: `encore-mert-benchmark-heads-v1`, one SageMaker T4 in Oregon, existing scoped
role, 7,200-second managed runtime limit. Runtime-based compute allowance is at
most $1.472 for this job, plus ancillary costs; combined with completed compute
this remains within the user's $10 allowance. A job limit is not an account-wide
billing cap. No endpoint or persistent notebook is created.

The eight predeclared families are:

1. Metadata MLP.
2. Metadata plus MERT-availability indicator.
3. Metadata plus original supplied audio and lyric summary features.
4. Those original features plus MERT-availability indicator.
5. Fixed-average MERT plus availability.
6. Metadata plus fixed-average MERT and availability.
7. Metadata plus learned MERT layer/window pooling and availability.
8. Original metadata/content summaries plus learned MERT pooling and availability.

Controls are refitted in the same environment and training recipe. Results may
differ slightly from earlier CPU baselines; new within-job comparisons are the
primary contrasts. Availability-only controls help distinguish useful audio
information from the missingness signal.

MERT's 94.4M parameters stay frozen. Each observed preview has six five-second
windows, 13 layer outputs and 768 values per layer. Normalization is fit on
observed training windows only. Fixed pooling averages normalized layer/window
vectors. Learned pooling uses shared softmax layer weights and a 128-unit tanh
window scorer; it is order invariant, without positional sequence modelling.
The regression head is 128 → 64 → 1, ReLU, dropout 0.2. Training uses AdamW
(learning rate 0.0003, weight decay 0.001), batch 512 and MSE on standardized
training targets. Up to 60 epochs, validation MAE early stopping with patience 8,
and restoration of the best actual validation MAE. Predictions are clipped to
0–100. One seed (230) and one configuration per family are used initially.

The job must validate all binary shards and exact development membership before
any fitting. It saves and reloads each model to reproduce validation predictions,
and uploads each completed family so a later interruption preserves results.
The internal worker budget may leave a documented partial model list.

No predictive gain from MERT is established yet. After completion, import with
`python scripts/aws/import_mert_heads.py <downloaded-result-bundle.tar.gz>`.
The importer verifies job provenance, cache audit, prediction membership, metrics
and saved parameter structures, then reports train/validation MAE, RMSE,
Spearman, artist-macro MAE, paired artist-bootstrap comparisons, observed-audio
and duplicate-preview sensitivity, and descriptive within-artist ranking.
Validation model selection makes those intervals exploratory. Test scoring,
multiple-seed confirmation, pairwise-loss training and semantic lyrics remain
separate future steps.

Latest observed AWS status: `InProgress / Downloading`; provisioning completed,
input download is underway. Model fitting and predictive results have not yet
been verified. Recorded service TrainingStartTime: 2026-11-06 06:31:25 UTC.

## Completed and verified: November 6 status check

The job completed at **10:40:55 PM Pacific on November 5** (06:40:55 UTC
November 6). All eight families completed. Worker cache validation and training
took 235.9 seconds; AWS billed 570 seconds including job overhead. The earlier
two-hour figure was a maximum runtime, not a measured duration forecast.
Compute for this job is approximately $0.1165; cumulative GPU compute for all
four jobs is approximately $3.3590 before credits and ancillary costs.

All 4,059 binary shards passed hash/content/identity checks before fitting.
The downloaded models, prediction membership and four metrics were verified
locally using `scripts/aws/import_mert_heads.py`; all saved parameter structures
load strictly. Outputs and diagnostics are under `runs/aws_mert_heads_v1/`.

| Model | Train MAE | Validation MAE | Val RMSE | Val Spearman | Val artist-macro MAE |
|---|---:|---:|---:|---:|---:|
| metadata | 7.831 | 8.826 | 11.227 | 0.699 | 8.856 |
| metadata_availability | 7.827 | 8.834 | 11.232 | 0.699 | 8.861 |
| summaries | 7.549 | 8.426 | 10.674 | 0.727 | 8.453 |
| summaries_availability | 7.099 | 8.419 | 10.684 | 0.727 | 8.407 |
| mert_fixed | 9.947 | 11.107 | 13.919 | 0.449 | 11.013 |
| metadata_mert_fixed | 7.022 | 8.450 | 10.692 | 0.728 | 8.367 |
| metadata_mert_learned | 7.043 | 8.451 | 10.675 | 0.729 | 8.327 |
| summaries_mert_learned | 6.833 | 8.361 | 10.577 | 0.732 | 8.315 |

Metadata plus fixed MERT improves validation MAE by 0.376 versus the same-job
metadata control (paired artist-bootstrap 95% interval [0.129, 0.641]). The
MERT-availability-only control does not explain this improvement. Learned pooling
does not improve over fixed pooling here: MAE gain -0.0013, interval
[-0.0806, 0.0661].

The combined original summaries plus learned MERT model has the lowest MAE,
8.361, but its incremental gain over original summaries is small and uncertain:
0.0649, interval [-0.0661, 0.1880]; versus summaries plus availability, gain
0.0584, interval [-0.0510, 0.1686]. These are one-seed, validation-selected
comparisons; no definitive gain over supplied features is established.
MERT alone performs substantially worse than metadata (11.107 MAE).

The best combined model's train/validation MAE gap is 1.528 points, indicating
remaining generalization error. Same-artist ranking is 54.96% for the combined
model versus 55.36% for metadata; same-artist/same-album accuracy is 52.64% versus
50.00%. These are descriptive ranking checks of absolute-score training, not a
pairwise-loss experiment. Pairwise bootstrap intervals and common-observed-audio
and unique-preview sensitivity are saved alongside the metrics.

No test scores were computed. Compute has shut down automatically; cached S3
inputs, results and logs remain. Next research priorities are seed stability,
stronger within-artist objectives and lyric quality/semantic representations,
without promoting this small validation gain into a final generalization claim.
