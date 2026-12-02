# ENCORE AWS MERT benchmark — SageMaker job completed

The first cloud job is a 12-track, label-free extraction benchmark. It measures
float32 and float16 CUDA inference with batches of 1, 4 and 8 five-second windows.
It verifies pinned model/audio hashes and compares output with our local pilot
before recommending a full extraction cost. No popularity model is trained.

## Account access

No AWS CLI profile or AWS credentials are configured in the local workspace.
Native Chrome access now works. The user selected access through their signed-in
AWS Console/CloudShell; no AWS credentials are copied into the local workspace.

To enable this route, in the ChatGPT desktop app open Settings → Computer use →
Any App and install/enable it. Approve the macOS Screen Recording and Accessibility
prompts for Codex Computer Use, approve Chrome access, and sign into the AWS Console
yourself. Credentials/MFA should not be pasted into this chat. Setup reference:
https://learn.chatgpt.com/docs/computer-use

## Reviewable job

The generated package is `output/aws_mert_benchmark/`:

- `launch_plan.json`: concrete resources, scope and planning budget.
- `user_data.sh`: startup script containing the worker and public input manifest.
- `manifest.json`: 12 training clip URLs/hashes and immutable model revision/hashes.
- `mert_gpu_worker.py`: standalone GPU worker, also tested locally in explicit CPU mode.

Rebuild with `python scripts/aws/build_benchmark_bundle.py`.

The worker requires CUDA on AWS and refuses a silent CPU fallback. Mixed precision
and batching must maintain cosine similarity of at least 0.999 against float32.
Its first reference window must also agree with the local pilot. The GPU worker
was tested locally for decoding, preprocessing, strict checkpoint loading,
reference matching, extraction and cache output; real CUDA/cloud timings remain
unmeasured until the AWS job runs.

## Launch settings and prerequisites

Check the account's credit balance/expiry and EC2 eligibility in Billing first.
Check the region's Running On-Demand G and VT instances quota: at least four vCPUs
are needed for one `g4dn.xlarge`. Do not assume reported credits imply GPU quota.

Use these settings in EC2's launch wizard after account access is available:

| Setting | Planned value |
| --- | --- |
| Name | ENCORE-MERT-benchmark |
| Region | us-east-1 |
| Instance count/type | One g4dn.xlarge, NVIDIA T4 |
| AMI | Amazon-provided Deep Learning Base OSS Nvidia Driver GPU AMI, Ubuntu 22.04, x86_64 |
| Purchase option | On-Demand |
| Key pair / instance IAM role | None |
| Network | Existing public subnet with outbound internet; no inbound security-group rules |
| Root storage | Encrypted gp3, at least the selected AMI's minimum size |
| Shutdown behavior | Stop |
| Metadata | IMDSv2 required |
| User data | Upload the generated user_data.sh |

The official AMI can be resolved through the SSM parameter
`/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id`,
or by selecting the current Amazon-provided image in the launch wizard.
Do not select a paid third-party Marketplace image.

AMI reference: https://docs.aws.amazon.com/dlami/latest/devguide/aws-deep-learning-x86-base-gpu-ami-ubuntu-22-04.html

## Cost and stopping

### Account readiness checked November 5, 2026

Native Chrome access now works and the AWS Console is signed in. The Stanford
CS230 credit has $100 remaining, expires February 28, 2027, and lists Amazon
Elastic Compute Cloud as an applicable service. Other credits do not expand the
authorized project spending budget.

The us-east-1 `Running On-Demand G and VT instances` quota (`L-DB2E81BA`) is
currently 0 vCPUs. Requested an increase to 4 vCPUs for one g4dn.xlarge using
CloudShell. Request `ea3ce7ffd79c4f449a0a82bd9fa9fd2fXfSgszXf` returned `PENDING`.
Check approval before launching. No EC2 instance, volume, security group, or
benchmark job was launched during this check.

Follow-up read-only quota inspection found EC2 On-Demand G/VT and EC2 G/VT Spot
quotas of zero in us-east-1, us-east-2, and us-west-2. A viable alternative may
exist in SageMaker: us-west-2 reports quota 1 for both ml.g4dn.xlarge and
ml.g5.xlarge training-job usage (also quota 1 for corresponding Spot training).
us-east-2 reports ml.g5.xlarge Spot training quota 1. Some paginated queries
were rate limited, so this is not a complete SageMaker quota inventory.
No SageMaker job has launched. Next investigate a bounded SageMaker training-job
wrapper for the extraction benchmark, existing execution-role permissions,
regional container availability/pricing, credit eligibility, S3 inputs/outputs,
and runtime limits before launch. A training job can run feature extraction;
it need not update the frozen MERT weights. Do not create new IAM permissions
through the browser without the required action-time confirmation.

Planning compute rate is $0.526/hour for Linux g4dn.xlarge in us-east-1. The
instance schedules a two-hour stop timer before installing dependencies and
schedules a stop one minute after success or failure. Two hours of instance
compute is approximately $1.05; allow up to roughly $5 for startup/setup margin
and ancillary costs for this benchmark. Recheck prices and credit scope at launch.

This is not an account-wide hard spending cap. The watchdog depends on successful
boot/user-data execution; verify its installation and instance state. EBS storage
persists after stopping and continues billing. Retrieve results, then remove the
temporary instance/volume after confirming that needed outputs are retained.
No EC2 resources have been created, so the actual AMI, subnet and root-volume
size have not been resolved or charged.

Official price feed:
https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20%28N.%20Virginia%29/Linux/index.json

## Retrieve and evaluate the benchmark

The job writes a compressed JSON result to the EC2 system log between
`ENCORE_RESULT_BEGIN` and `ENCORE_RESULT_END`. No SSH access or S3 credentials are
needed to retrieve these timings. Use EC2's Get system log or:

```bash
aws ec2 get-console-output --region us-east-1 --instance-id INSTANCE_ID --latest --query Output --output text > system_log.txt
python scripts/aws/decode_benchmark_console.py system_log.txt
```

The decoder rejects CPU-only or failed output. Inspect actual throughput, peak
VRAM, precision agreement and download failures before launching a full run.
GPU benchmark embedding files remain on the stopped disk; this small benchmark
does not replace the full extraction cache or retrain the popularity model.

The test split and historical popularity/follower values are untouched.

## SageMaker alternative — launched after approval

See `reports/sagemaker_benchmark_review.md` and `output/aws_mert_sagemaker/`.
The account initially had no SageMaker execution role. The created role is
restricted to this benchmark's S3 input/output prefix, official PyTorch image,
and benchmark log streams, with account/region-restricted service trust.
The user explicitly approved creating this role and launching the job, with a
$10 benchmark allowance. `EncoreMertBenchmarkRole` and the private encrypted
bucket were created, then `encore-mert-benchmark-v1` was accepted by SageMaker in
us-west-2. Final status: Completed; 370 billable seconds. Downloaded CUDA results
passed verification. Selected float16 batch-eight inference took 0.955 seconds
for 12 clips, projecting 1.435 development inference hours ($1.056 compute),
excluding downloads, startup, failures and storage. The benchmark itself implies
$0.07564 compute at list rate; invoice/credit application is not yet verified.
See `reports/aws_mert_benchmark_findings.md` and `runs/aws_mert_sagemaker_v1/`.

The Oregon SageMaker On-Demand training rate is $0.736/hour for ml.g4dn.xlarge
($1.408/hour for ml.g5.xlarge), verified in the regional AWS price feed.
The prepared T4 job has a one-hour maximum runtime, one instance, 30 GB storage,
no warm pool, no endpoint, and a $10 user-approved allowance. S3 artifacts and
CloudWatch logs persist after compute stops and have small ongoing storage costs.

## Full-development run now launched

The larger streaming coverage pilot completed with 994/1,000 usable features;
six previews failed the current 30-second policy. The complete 63-shard cache
passed verification. All 64,942 development tracks were then submitted as
`encore-mert-benchmark-stream-full-v1` at 5:17 PM Pacific on November 5.
Last verified status is InProgress/Pending, with one ml.g4dn.xlarge and an
eight-hour service-enforced runtime limit. Test tracks are excluded.
See `reports/mert_stream_pilot_findings.md` for throughput, cost, and output
locations. The full cache and popularity-head training are not complete yet.

## Latest: full extraction complete, head job submitted

See `reports/mert_full_extraction_findings.md` for verified coverage and the
predeclared eight-family comparison. The full extraction's compute has stopped.
Head job `encore-mert-benchmark-heads-v1` uses the existing role and one T4;
max runtime is two hours. At the initial post-launch check it was `InProgress /
Pending`, waiting for AWS resource provisioning. This is not evidence that
model fitting has begun. Closing CloudShell/Chrome does not stop the managed job.

In the existing authenticated CloudShell, status is available with:

```bash
python3 encore_mert_heads/sagemaker_cloud.py status
```

After it reports `Completed`, retrieve the **head** model archive (small, unlike
the full extraction archive) and wrap it with its receipt:

```bash
python3 encore_mert_heads/sagemaker_cloud.py retrieve
python3 - <<'PY'
import boto3,json,pathlib,tarfile
p=pathlib.Path('encore_mert_heads')
d=boto3.client('sagemaker',region_name='us-west-2').describe_training_job(TrainingJobName='encore-mert-benchmark-heads-v1')
assert d['TrainingJobStatus']=='Completed'
(p/'job_description.json').write_text(json.dumps(d,default=str))
with tarfile.open('encore_heads_results.tar.gz','w:gz') as t:
    for name in ['model.tar.gz','job_description.json']:
        t.add(p/name,arcname=name)
PY
```

Download `encore_heads_results.tar.gz` through CloudShell Actions → Download file.
Then, in the local project environment:

```bash
python scripts/aws/import_mert_heads.py ~/Downloads/encore_heads_results.tar.gz
```

The importer checks exact development membership, reported metrics and saved
parameter structures, and computes paired artist-bootstrap and ranking checks.
It uses no AWS credentials and makes no requests to AWS. All test scores remain
reserved for final locked model evaluation. If AWS reports failure, inspect the
CloudWatch logs before relaunching; each completed family was uploaded under
`encore-benchmark/outputs/heads-v1/` and need not be discarded.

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

November 6 depth/regularization update: all 39 fits (13 configurations, three seeds)
completed with the exact original combined-input cache and normalization. Baseline
predictions reproduced exactly; all 4,059 shards and all new saved results verified.
Stronger weight decay yields primary validation MAE 8.3329 versus 8.3608, but its
paired gain interval includes zero; three-seed means are 8.3558/8.3613. Dropout
reduces the average gap without improving mean validation. No deeper head improves
mean validation MAE in this grid. Test remains untouched. Job billed 2,476 seconds
(~$0.5062); five-job compute total ~$3.8652 before credits/ancillary costs. Compute
has stopped. See `reports/depth_regularization_findings.md` for full results.

November6 progress snapshot: the18-fit artist-grouped learning-curve study has
completed and been verified; combined MAE9.013/8.674/8.361 at quarter/half/full
training size. The six completed jobs total ~$4.0290 compute before credits and
ancillary costs. Development lyric audit and frozen multilingual encoder pilot
passed. Semantic extraction was submitted; results are not yet imported/verified.
Semantic prediction, pairwise-loss training and structured fusion are pending.
See `reports/research_progress.md` for current statuses. Test remains untouched.
