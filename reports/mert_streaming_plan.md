# ENCORE streaming MERT extraction and trainable-head implementation

Status, November 5, 2026: 1,000-track SageMaker coverage pilot completed as
`encore-mert-benchmark-stream-pilot-v1` in Oregon: 994 successful, six outside
the current 30-second audio policy. All checkpoint artifacts verified. It reuses the
approved role/bucket permissions and the $10 allowance including the earlier
$0.07564 compute benchmark. One T4, one-hour maximum job runtime; worker budget
30 minutes. Full-development extraction subsequently launched as
`encore-mert-benchmark-stream-full-v1`, with all 64,942 development tracks and
an eight-hour AWS job limit. MERT popularity training has not launched.
See `reports/mert_stream_pilot_findings.md` for measurements and the launch record.

## Pilot membership and audio policy

The first 1,000 development track IDs by SHA256(`mert-pilot-230:` + track ID)
were selected independently of popularity, artists, or audio availability.
Membership is 803 train and 197 validation tracks; no test tracks are included.
Input manifest contains track IDs and published preview URLs, not labels or
artist metadata. Model hashes and the locked split hash accompany it.

Four download workers prepare at most 16 clips at a time. Requests have finite
timeouts, at most two attempts, and a 2 MiB limit. URLs must be HTTPS on p.scdn.co.
The initial compatible policy accepts approximately 30-second previews that
resample into six full five-second windows (tiny MP3 tails may be discarded,
as in the original pilot). Other durations and unavailable/undecodable audio
are recorded as failed observations; no waveform or embedding is imputed.
Actual downloaded audio hashes are recorded for later recording-overlap audits.
Shorter previews require a separately validated policy; they are not silently
accepted with fabricated content.

File-backed MP3 decoding is used because concurrent libsndfile BytesIO readers
crashed on the local Mac during development. The same decoded waveform recipe
then passed a two-clip reference check. Temporary audio files are removed after
decoding rather than accumulating all waveforms on disk or in memory.

## Checkpoints and resumption

`scripts/aws/mert_stream_worker.py` loads pinned frozen MERT once and runs CUDA
float16 autocast, eight windows per inference batch. Each 16-track shard stores
successful IDs, `(N,6,13,768)` float16 means, and offsets. Its companion JSON lists
every attempted ID, failure reason or observed hash, the shard SHA-256 and input
manifest SHA-256. Upload data first, then receipt, to the approved private S3
output prefix. The receipt is the commit marker.

A local restart can reuse verified completed shards without inference. For a new
cloud job, the authenticated controller retrieves committed shard/receipt files
and uses `scripts/aws/build_stream_resume.py` to produce a continuation manifest.
It rejects hash, membership or input-manifest mismatches. By default it requeues
only unattempted tracks; `--retry-failed` also requeues failures. Keep prior
receipts when combining outputs. Output-reading permissions are not added to the
execution role; the controller uses the already authenticated account session.

The final pooled feature file stores `(N,13,768)` means. Full segment/layer shards
remain available for temporal pooling experiments. `scripts/aws/import_stream_pilot.py`
will validate the AWS receipt, exact input membership, every shard hash, finite
features, shape/dtype/offsets, and agreement of pooled features with shard means.

## Trainable branch, implemented but not trained

`scripts/mert_models.py` defines:

1. A softmax weighting of the 13 MERT hidden-state outputs, shared across windows.
2. A two-layer attention scorer over the six window vectors and weighted pooling.
3. Optional concatenation with metadata and an audio-availability flag.
4. A 128 -> 64 -> 1 regression head with ReLU and dropout 0.2.

MERT itself remains frozen. Training updates pooling and head parameters. A fixed
uniform layer/window average is supported as an ablation. Window attention is
invariant to window order; it does not model positional sequence information.
Feature normalization must be fitted using training tracks only before fitting
these heads. Missing segments are masked, and all-missing audio pools to zero.

Three tests passed for missing-window invariance, finite all-missing behavior,
pooling-gradient flow and equivalence of fixed pooling to averaging. Local
streaming smoke tests reproduced earlier embeddings (last-layer cosine above
0.99999998), recorded a deliberately missing URL, and reused checkpoints with
zero repeated inference. Controller resumption skipped committed attempts and
included only failures when retrying was explicitly selected.

This code does not change the previously trained MLP models or their results.
The new pooling/head parameters have not been fitted, and no predictive gain
from MERT is established. After coverage and sustained throughput are measured,
prepare full extraction within the remaining budget, audit newly observed
duplicate audio hashes, and compare trained predictors on identical cohorts.

## Latest execution status

The full extraction completed on November 5 with 64,662/64,942 successes.
The first eight-family regression-head job is now submitted; the code above is
no longer merely a proposed implementation. At the post-launch check AWS was
waiting to provision its T4. Binary validation and predictive results are pending.
See `mert_full_extraction_findings.md` for current scope, audit and training recipe.

Latest observed AWS status: `InProgress / Downloading`; provisioning completed,
input download is underway. Model fitting and predictive results have not yet
been verified. Recorded service TrainingStartTime: 2026-11-06 06:31:25 UTC.

November 6 verified update: `encore-mert-benchmark-heads-v1` completed all eight
models at 10:40 PM Pacific on November 5. All binary shards verified; artifacts
imported and metrics recomputed locally. Best validation MAE is 8.361 for
original summaries plus learned MERT, versus 8.426 for summaries alone; the
paired bootstrap interval for this small incremental gain includes zero.
MERT plus metadata improves over metadata alone, but learned pooling does not
improve over fixed pooling in this run. AWS billed 570 seconds (~$0.1165);
cumulative GPU compute is ~$3.359 before credits/ancillary costs. Test remains
unscored. See `reports/mert_full_extraction_findings.md` and
`runs/aws_mert_heads_v1/verified_metrics.csv`. Compute has stopped automatically.
