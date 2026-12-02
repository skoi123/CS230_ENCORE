# ENCORE: completed AWS MERT benchmark

On November 5, 2026 (Pacific), SageMaker job `encore-mert-benchmark-v1`
completed successfully on one ml.g4dn.xlarge/Tesla T4 in Oregon. Compute has
ended. The user authorized a $10 benchmark allowance and the scoped execution
role. No full-data extraction or MERT popularity-head training was launched.

## Measured performance

Twelve training previews produced 72 five-second windows. Frozen MERT-v1-95M
used the same pinned checkpoint, resampling, normalization, and split manifest
as the local pilot. Model/audio SHA-256 checks ran in the worker. The downloaded
artifact passed identity, CUDA, finite-value, dtype, shape, offset, and reference
checks: all 12 caches have shape (6,13,768), float16.

| Precision | Batch size (5s windows) | Median inference for 12 clips | Clips/s | Peak allocated CUDA GiB |
| --- | ---: | ---: | ---: | ---: |
| float32 | 1 | 2.550 s | 4.706 | 0.478 |
| float16 | 1 | 2.482 s | 4.834 | 0.504 |
| float16 | 4 | 0.997 s | 12.034 | 0.882 |
| float16 | 8 | 0.955 s | 12.568 | 1.400 |

Timings are medians of two measured repetitions after warm-up. Batch eight was
fastest among those tested; larger batches have not been benchmarked. The worker
uses CUDA autocast for float16 computation; model weights remain float32.
Minimum segment/layer cosine similarity against float32 was 0.999775.
The first-window float32 reference cosine against the local cached vector was
0.999999990. These checks do not prove identical downstream model performance.

Audio download/decode/resampling for these 12 clips took 1.182 seconds. The
worker took 21.403 seconds including model preparation, audio, warm-up, all
configurations/repetitions, and saving. AWS reported 370 billable seconds;
approximately 307 seconds were training-image download. Saved embedding files
total 1,342,104 bytes. Versions: PyTorch 2.8.0+cu129, Transformers 4.38.2,
NumPy 1.26.4.

## Cost and extrapolation

At the verified SageMaker Oregon training list rate of $0.736/hour, the reported
370 billable seconds imply **$0.07564 compute**, before credit application.
This is a rate-based compute estimate, not a finalized invoice total. S3,
CloudWatch, and other ancillary charges are excluded. The $10 allowance was
not a hard account-wide billing cap; the job had a one-hour runtime limit.

At the selected measured throughput, 64,942 training/validation tracks project
to **1.435 hours and $1.056 in inference compute**. This excludes bulk downloads,
model/container startup, long-tail request failures, retries, sustained-run
changes, preprocessing, output upload, and storage. The 12 previously checked
URLs do not establish whole-cohort availability. Do not extrapolate the complete
21-second worker benchmark, which repeats inference across configurations, as
the production extraction cost per batch.

Compared with the local sequential cached-pipeline estimate of 20–30.5 hours,
batched AWS extraction is promising. Those measurements cover different stages,
so their ratio is not a controlled hardware speedup estimate.

## Resources and next experiment

The completed managed job leaves no running notebook, endpoint, EC2 instance,
or warm pool. Its private encrypted S3 inputs/results, log group/streams, and
`EncoreMertBenchmarkRole` remain; storage/logging may incur small ongoing charges.
The role has access only to the benchmark prefixes, official image, and scoped
logs. Keep outputs until a cleanup decision; no permanent deletion was performed.

Next prepare a resumable extraction job, streaming bounded batches rather than
loading all audio into RAM. Use checkpointed S3 outputs, pinned manifests,
recorded failure reasons, limited retries, and explicit modality masks. A larger
development-only pilot should establish actual URL coverage and sustained total
throughput before a full run. Reuse training-only preprocessing and compare
metadata and MERT models on identical track subsets. Test evaluation remains
locked. This benchmark establishes extraction feasibility, not predictive gain.

## Evidence

- `runs/aws_mert_sagemaker_v1/verified_summary.json`: verified measurements/cost.
- `runs/aws_mert_sagemaker_v1/result.json`: all worker measurements.
- `runs/aws_mert_sagemaker_v1/job_description.json`: AWS completion/runtime receipt.
- `runs/aws_mert_sagemaker_v1/embeddings/`: 12 compact embedding files.
- `output/aws_mert_sagemaker/`: exact reviewed inputs, job config and role policies.
- `scripts/aws/import_sagemaker_result.py`: validates and imports the download.

Price source: https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/us-west-2/index.json
