# Milestone assembly notes

Status: content draft prepared; not a final submission PDF.

Verified course instructions on November 5, 2026:
https://cs230.stanford.edu/project/

- Deadline: November 10, 2026, 11:59 PM PST.
- Required course milestone template; at most three pages excluding references.
- Include full project title and every author's full name.
- Include introduction, dataset, current approach/training, partial held-out
  results, and precise remaining work.
- Submit one group submission through Gradescope and tag team members/pages.

Pending author input: full team names and the official template. The public
project page states the template requirement but exposes no milestone-template
download link in its current page links. Check course Ed/Gradescope for it.
Do not assume a generic LaTeX layout satisfies the requirement.

Before submission: transfer milestone_draft.md into that template, shorten as
needed, render and inspect page count/layout, verify all author details, and
have the team review interpretation and AI disclosure. No submission has been
made. References and the AI disclosure need appropriate placement under course
instructions; do not assume the disclosure is exempt from the page limit.

Evidence used for this draft:
- runs/metadata_baselines_v1/validation_metrics.csv
- runs/content_baselines_v1/validation_metrics.csv
- runs/content_baselines_v1/paired_validation_bootstrap.json
- runs/development_diagnostics_v1/train_validation_metrics.csv
- runs/development_diagnostics_v1/within_artist_ranking.csv
- reports/current_model_review.md
- reports/content_baseline_findings.md
- AWS_BENCHMARK.md

EC2 alternative: request ea3ce7ffd79c4f449a0a82bd9fa9fd2fXfSgszXf for
us-east-1 EC2 Running On-Demand G and VT instances (L-DB2E81BA), desired quota
4 vCPUs. Last observed status PENDING. Watch for an AWS Service Quotas/Support
approval, denial, or request for information. Approval alone does not launch
an instance or run MERT. Verify the effective quota before launching.

The AWS benchmark subsequently completed through SageMaker's existing Oregon
quota. Verified artifacts are in runs/aws_mert_sagemaker_v1; the draft now
includes its measurements. This is frozen extraction only: MERT popularity-head
results and full extraction remain uncompleted. See
reports/aws_mert_benchmark_findings.md for measured versus extrapolated numbers.
