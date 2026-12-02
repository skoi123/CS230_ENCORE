# Current research progress — November 6, 2026

This is a progress snapshot, not a declaration that the full project is finished.
The test set remains unscored. Earlier results remain available in the README.

| Work | Status | Evidence |
|---|---|---|
| Original baselines and MERT comparisons | Complete and verified | README and results/ |
| Depth/regularization study | Complete: 39 fits, three seeds | depth_regularization_findings.md |
| Artist-grouped data-size study | Complete: 18 fits, validation metrics independently recomputed | artist_learning_curve_findings.md |
| Development lyric-quality audit | Complete; heuristic risk flags and training-only manual review | semantic_lyrics_audit/summary.json |
| Multilingual encoder smoke test | Passed on eight training excerpts; frozen 117.7M encoder, 384-dimensional vectors | ../results/semantic_lyric_pilot_v1/summary.json |
| Full semantic lyric extraction | Queued: AWS waiting for capacity, checked at 3:32 p.m. Pacific | No extraction output verified yet |
| Semantic lyric prediction branch | Implemented and locally checked; GPU fitting pending | No predictive benefit claimed |
| Within-artist pairwise-loss training | Implemented and locally checked; GPU fitting pending | Previous completed ranking checks evaluated absolute-score models only |
| Structured multimodal fusion comparison | Implemented and locally checked; GPU fitting pending | No new fusion result claimed |
| Final model lock, test evaluation, report/poster | Pending | Test remains untouched |

## New data-size result

The combined pipeline's mean validation MAE improves **9.013 → 8.674 → 8.361**
with **13,399 → 26,495 → 53,626** training tracks. Both metadata and content
preprocessing were refitted on each nested training subset. This suggests more
labelled training artists still help over the observed range; it does not prove
more data is the only remaining bottleneck or guarantee gains beyond this range.

## Lyric quality and availability policy

There are 55,339 development tracks with present raw lyric text (45,838 training,
9,501 validation). Training-only review found clear text/title mismatches among
high-risk groups, but flags are not verified error labels. Some flagged texts
are legitimate; no tracks were removed and no targets were used to create rules.

The main planned lyric branch will treat high-risk text as unavailable; a broad
ablation retains every present text. Both availability flags will be supplied to
appropriate controls, so gains cannot be attributed solely to a new mask.
The conservative rule uses Unicode letter/character counts rather than an English-
centric whitespace-word minimum. It retains 34,468 training and 7,773 validation
texts. See the audit summary for the complete rule and flag counts.

## Semantic encoder and current execution

Encoder: [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2),
pinned revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. It is frozen; only later
prediction/projection/fusion networks will be trained. We verify safetensors/model
file hashes and do not use remote custom model code. Text inference runs in our
AWS job, not through a remote text-inference API.

Extraction uses tokenizer-defined 128-token chunks, at most 16 uniformly selected
chunks, attention-mask mean pooling, length-weighted aggregation, and normalized
384-dimensional vectors. Character/chunk caps are recorded. The local pilot checks
finite unit-normalized outputs and batch-padding invariance; it does not establish
full-lyric throughput or popularity performance.

Job `encore-mert-benchmark-semantic-lyrics-v1` was submitted using the existing
scoped role and one T4, with a one-hour runtime limit. No outcome or semantic
prediction gain is claimed until result import succeeds. The next training work
is the semantic branch, matched availability controls, pairwise objectives and
one structured fusion comparison. Implementations, bounded job preparation and
independent result importers are now written. Thirteen relevant unit tests and
forward/backward smoke checks for all14 model families pass; GPU fitting has not
started. The42-fit plan uses three seeds and a90-minute runtime bound. See the
[fixed study plan](multimodal_study_plan.md) for objectives, controls, selection
rules and limitations. The builder requires verified extraction before packaging.

Completed-job compute currently totals about **$4.0290**, before credits and
excluding storage/logs/requests and the not-yet-verified semantic job.

Raw lyrics, review excerpts, embeddings, weights, per-track predictions and cloud
input bundles remain outside GitHub. The public files contain code and aggregate
results. Project partners still need the private artifacts to reproduce fitting.
