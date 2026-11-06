# ENCORE 1,000-track MERT coverage pilot and full-run launch

The coverage pilot completed on November 5, 2026 (Pacific). All 63 checkpoint
shards and pooled features were downloaded and verified against their hashes,
receipts, exact input membership, array dimensions/dtypes and finite values.

| Partition | Attempted | Successful | Outside current audio policy |
| --- | ---: | ---: | ---: |
| Training | 803 | 798 | 5 |
| Validation | 197 | 196 | 1 |
| Total | 1,000 | 994 | 6 |

All failures reported `requires_30_second_preview`; the worker currently requires
approximately 30-second previews with supported channel counts, yielding six
full five-second windows. These cases are not evidence of HTTP unavailability.
They remain explicit failed feature observations. No fabricated embeddings or
silent cohort removals were made. The 99.4% success rate is a pilot observation,
not a guarantee for the full dataset. No duplicate downloaded audio-file hashes
were found among the 994 successes; audio fingerprinting beyond byte hashes
remains outstanding.

## Time and cost

- Audio download/decode/resampling: 124.602 seconds.
- CUDA inference: 79.755 seconds.
- Direct checkpoint upload: 6.395 seconds.
- Complete worker elapsed time: 232.603 seconds, including model preparation,
  feature compression and bookkeeping as well as the stages above.
- AWS billable time: 569 seconds, including container startup and artifact upload.
- Estimated compute at $0.736/hour: $0.11633; cumulative with the initial 12-clip
  benchmark: $0.19197. Ancillary charges and final credit application excluded.

Scaling total worker elapsed time by track count projects **4.196 hours** for
64,942 tracks, excluding image startup/final artifact upload and possible
sustained-run changes. This includes observed download/preprocessing overhead
and is more relevant than the earlier 1.435-hour inference-only extrapolation.
At list rate this worker-time projection is about $3.09 compute, before additional
startup/storage/logging costs. The previously stated 20-30.5-hour estimate was
for a small local sequential cached pipeline, a different timing scope.

## Full-development extraction launched

After this verification, AWS accepted `encore-mert-benchmark-stream-full-v1`
at **5:17 PM Pacific on November 5, 2026**. Last verified status: InProgress,
stage Pending/provisioning. This is a launch record, not completion evidence.

- All 64,942 locked development IDs: 53,626 train and 11,316 validation.
- No test tracks, labels, lyrics or artist metadata in extraction inputs.
- One Oregon ml.g4dn.xlarge/Tesla T4 with the same verified worker and preprocessing.
- Same approved scoped execution role and encrypted private bucket.
- Worker time budget seven hours; AWS job maximum runtime eight hours.
- Maximum runtime compute at list rate $5.888. Together with completed pilots,
  about $6.08 compute even at that limit, leaving room in the authorized $10
  allowance for ancillary costs. This is not a hard account-wide billing cap.
- Save data plus hash receipt every 16 attempted tracks. Preserve explicit
  failure records. Managed compute ends automatically on completion or job limit.

The full run intentionally repeats the small pilot IDs so the complete cache
has one consistent input manifest and output lineage. No popularity head has
been trained on MERT yet. The implemented trainable layer/window pooling branch
will be compared after the complete feature cache is validated. Test evaluation
remains untouched.

## Artifacts and follow-up

- Pilot evidence: `runs/aws_mert_stream_pilot_v1/verified_summary.json`,
  `extraction_summary.json`, `coverage_audit.json`, and `job_description.json`.
- Full-run inputs/configuration: `output/aws_mert_stream_full/`.
- S3 checkpoints: `s3://encore-mert-benchmark-461905260955-us-west-2/encore-benchmark/outputs/stream-full-v1/`.
- CloudShell source folder: `/home/cloudshell-user/encore_stream_full`.
- Check status: `python3 encore_stream_full/sagemaker_cloud.py status`.

On completion, validate summary and committed shards, audit audio-file hashes for
new recording overlaps, and assemble training features. Download/validate the
large full cache in bounded pieces rather than loading the complete model.tar.gz
into memory; the small-pilot importer is intentionally size-limited. If timed out,
retrieve committed receipts and produce a continuation manifest using
`scripts/aws/build_stream_resume.py`; account for costs before another job.

The separate PDF the user mentioned was not visible in the project folder during
the check; only the original November 3 proposal was found. Filename/path is
pending. This does not block audio extraction.

## Completion confirmed

The full job completed at 9:27 PM Pacific on November 5, 2026. An authenticated
SageMaker status check and S3 summary read confirmed all 64,942 tracks attempted,
64,662 successful feature extractions, and 280 failed observations. AWS reported
14,921 billable seconds (about $3.05 compute; about $3.24 including both pilots,
excluding ancillary charges and credit application). Compute has ended. The
full shard cache still needs integrity/coverage/recording-overlap validation,
and failure reasons need review before fitting the MERT popularity heads.
