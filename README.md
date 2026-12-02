# ENCORE — CS230 project

**Aliya Alsafa and Sahil Koita**

## Files to submit

- **Code:** [deliverables/ENCORE_code_submission.zip](deliverables/ENCORE_code_submission.zip)
- **Report reading draft:** [deliverables/ENCORE_final_report_draft.pdf](deliverables/ENCORE_final_report_draft.pdf)

The code ZIP contains the final pipeline, feature extraction, configs, requirements
and focused tests. The report is separate. The [course instructions](https://cs230.stanford.edu/project/)
require organized code; data and additional libraries do not need to be included.

## Current workspace

| Folder | Purpose |
|---|---|
| `scripts/` | Final data, feature-extraction, training and evaluation code |
| `tests/` | Focused synthetic tests |
| `configs/` | Experiment grid, pinned model hashes and fixed analysis inputs |
| `final_report/` | Editable LaTeX report, figures and compiled PDF |
| `deliverables/` | Code ZIP and report PDF to review/upload |
| `tools/` | Submission builder, result summary and detailed run instructions |
| `results/` | Final experiment and random-split result records |
| `SpotGenTrack/`, `data/`, `runs/` | Local dataset, feature caches and experiment artifacts |
| `archive/` | Earlier experiments, notes, notebooks and temporary outputs |

Data/cache folders retain their original paths so the pipeline still works.
Archived files were moved, not deleted. See `archive/folder_cleanup_plan.json`
for the source/destination map. `archive/local/` is excluded from Git.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Full fitting needs the separate dataset and feature caches. The self-contained
[code instructions](tools/submission_readme.md) explain preprocessing, extraction,
training, cache handoff and independent evaluation. GitHub does not contain the
private prepared bundle; request it from a project owner. Bundle assembly refuses
overwrites unless explicitly requested and retains the previous bundle as a backup.
The tests use artificial data and do not score the real test set.

The learning-curve plot uses a saved historical training-size experiment;
`configs/learning_curve_provenance.json` identifies its archived generators and
protocol. It is separate from the final experiment grid. The development-only
constant baseline can be reproduced with `python scripts/constant_baseline.py`.

Inspect saved aggregate results without the dataset or third-party packages:

```bash
python3 tools/summarize_results.py
```

Rebuild and verify the code ZIP:

```bash
python3 tools/make_submission.py
python3 tools/make_submission.py --verify deliverables/ENCORE_code_submission.zip
```

The final model configurations and saved test results were preserved by this
folder cleanup. The locked test has already been evaluated; reproductions use a
fresh run directory.
