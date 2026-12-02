# ENCORE SageMaker benchmark launch record

Launched November 5, 2026 after explicit user approval to create the role and
run the benchmark with a $10 allowance. Created the scoped role and encrypted
private bucket below. SageMaker accepted `encore-mert-benchmark-v1` in us-west-2;
final status is Completed, with 370 billable seconds. Downloaded results passed
verification; see `reports/aws_mert_benchmark_findings.md`. Compute has ended;
S3 artifacts, logs and the scoped role remain. Estimated compute cost is $0.07564
before credits, excluding ancillary charges.

## Concrete first run

- Region: US West (Oregon), us-west-2.
- One On-Demand ml.g4dn.xlarge (NVIDIA T4); existing training-job quota is 1.
- Maximum training runtime: 3,600 seconds; no persistent notebook, endpoint, or
  warm pool. Compute at the runtime limit is $0.736; user allowance is $10 including
  setup and ancillary charges. This is not an account-wide hard spending cap.
- 30 GB temporary training storage; results retained in private S3.
- Exactly 12 previously checked training audio previews; no popularity labels,
  artist metadata, raw lyrics, or test tracks are uploaded.
- Frozen MERT 95M checkpoint with pinned revision and SHA-256 verified files.
- Compare float32/float16 and batches 1, 4, 8; check agreement with the local
  pilot and save timings, GPU memory, and compact embeddings.
- The worker refuses a CPU fallback. The AWS service enforces the job runtime;
  installation and worker subprocesses also have timeouts.

## Approved access

Create `EncoreMertBenchmarkRole`, assumed only by SageMaker for this AWS account
in us-west-2. Its inline policy grants:

- Reading benchmark code/manifest in the new bucket's `encore-benchmark/inputs/`
  prefix, and writing only `encore-benchmark/outputs/`.
- Listing only the benchmark prefix and locating this bucket.
- Pulling AWS's official PyTorch training image. ECR's authorization-token action
  requires a wildcard resource; image-fetch actions name only that repository.
- Creating the SageMaker training log group and writing benchmark log streams.

It grants no IAM administration, user access keys, other-bucket access, object
deletion, or ability to launch additional compute. The role remains until cleanup;
job compute stops automatically. S3 files and logs remain for retrieval and incur
storage charges. The existing unrelated course bucket is not reused.

Bucket: `encore-mert-benchmark-461905260955-us-west-2`, with all public-access
blocks enabled and AES256 server-side encryption. No public bucket policy is set.

Exact reviewable files:
- `output/aws_mert_sagemaker/role_trust.json`
- `output/aws_mert_sagemaker/role_policy.json`
- `output/aws_mert_sagemaker/training_job.json`
- `output/aws_mert_sagemaker/review.json`

## Validation and execution

Build with `python scripts/aws/build_sagemaker_bundle.py`. The job and role JSON
passed the AWS API schema validators; two focused tests passed for restricted
data access, service trust, one-instance limit, and runtime/no-warm-pool settings.
The underlying extraction worker previously passed an explicit local CPU smoke
test against the cached MERT reference. CUDA/container execution remains untested
until this job runs.

After action-time role approval (received), transfer the generated package to authenticated
CloudShell, run `python3 sagemaker_cloud.py prepare`, allow IAM propagation, then
`python3 sagemaker_cloud.py launch`. Status/retrieval use the corresponding
`status` and `retrieve` actions. There is no automatic retry or full-data launch.
The prepare command fails rather than modifying an existing role of the same name.
All package hashes are checked before any command.

Retrieve `model.tar.gz` only after successful completion, validate the CUDA result
and manifest, and report measured throughput/cost limitations. A successful
extraction benchmark is not evidence of better popularity prediction.

References:
- AWS regional price feed: https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/us-west-2/index.json
- AWS official container: https://github.com/aws/deep-learning-containers/blob/main/docs/src/data/pytorch-training/2.8-gpu-sagemaker.yml
- SageMaker training image execution: https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-dockerfile.html

The computer-use tool's policy requires confirmation at action time for actions
that create or materially expand security-sensitive access. That applies to
creating this IAM role even though the benchmark spending is already authorized.
