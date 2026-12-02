# ENCORE first content experiment and feasibility findings

These are development results from `content_baselines_v1` on the locked
`single_artist_v1` cohort. Test data has not been evaluated. This working analysis
is not a submission report.

## What was trained

Separate MLPs use audio only, lyric statistics only, both content modalities, and
content plus metadata. Audio consists of 13 Spotify descriptors and 207 supplied
low-level summaries; lyrics consist of six supplied stylometric statistics. There
are no MERT or sentence-transformer representations in this experiment.

Every family uses three preset configurations and the same loss, optimizer,
training rows, validation rows, epoch limit and early-stopping procedure as the
metadata MLP. Metadata preprocessing is reused. Content preprocessing uses a fixed
signed-log transform, training-only median imputation/standardization and clipped
z-scores. Missing-modality flags are explicit. Input dimensions and parameter counts
differ, so this is not a fully capacity-matched architecture study.

## Main validation comparison

All rows below use the same 11,316 tracks from 5,036 validation artists absent
from training. Errors are original 0–100 popularity points.

| Model | MAE | RMSE | Spearman | Artist-macro MAE |
| --- | ---: | ---: | ---: | ---: |
| Metadata MLP | 8.833 | 11.235 | 0.700 | 8.851 |
| Audio only | 11.332 | 14.205 | 0.390 | 11.431 |
| Lyric statistics only | 11.903 | 14.772 | 0.304 | 11.842 |
| Audio + lyric statistics | 11.012 | 13.829 | 0.449 | 11.101 |
| Metadata + availability flags | 8.736 | 11.144 | 0.706 | 8.879 |
| Metadata + audio | 8.455 | 10.725 | 0.724 | 8.461 |
| Metadata + audio + lyric statistics | **8.424** | **10.668** | **0.728** | **8.431** |

The combined model improves MAE by **0.408 points (4.6%)** over metadata alone.
Its exploratory paired artist-bootstrap interval is **[0.204, 0.625]** points.
It also improves on metadata plus feature-availability flags by **0.312 points**,
with interval **[0.150, 0.471]**. Thus the observed gain is not explained entirely
by whether feature rows are missing.

Audio plus metadata captures most of the improvement. Adding lyric statistics and
their availability flag improves another **0.031 points**, with interval
**[-0.030, 0.093]**. This does not establish an incremental lyric benefit, nor does
it isolate lyric values from lyric availability. It says nothing decisive about
semantic lyric embeddings, which have not been tested.

The selected combined model has MAE **8.424, 8.401 and 8.418** at seeds 230, 231
and 232. Audio plus metadata has **8.455, 8.436 and 8.463**. Seed 230 remains the
primary result; the best seed was not substituted. All configurations/checkpoints
were selected on validation, so these intervals are exploratory and do not adjust
for tuning or capture all training variability. A final test comparison is still needed.

## Coverage and repeated-text sensitivity

The same fitted models were evaluated on the 8,857 validation tracks with complete
audio/lyric summaries: metadata MAE **8.717**, combined MAE **8.493**. This is a
common subset comparison; models were not retrained on only complete cases.

The lyric audit found **4,858 validation tracks** whose normalized lyric text also
appears in training. Covers or versions can legitimately share lyrics, but shared
text deserves a separate evaluation before interpreting semantic representations.
On the remaining **6,458 validation tracks, including missing-text cases**, metadata
MAE is **9.017** and combined MAE **8.769**. The improvement therefore persists in
this post hoc sensitivity subset, although it is smaller. This is not an estimate
for a clean, entirely novel-lyrics population.

## Can we obtain actual audio?

Yes for the bounded sample checked: **60/60 original preview URLs returned HTTP
200 and decoded successfully**. Sampling balanced five popularity and three follower
quantile bins, taking four tracks per cell and at most one per training artist.
All decoded clips were approximately **30 seconds at 44.1 kHz**; none were nearly
silent and no file hashes were duplicated within the sample. About **21.8 MB** of
audio was cached under `data/audio_feasibility/`.

This supports a MERT extraction pilot. It does not establish whole-dataset
availability. MERT's required resampling, inference speed, storage requirements and
handling of unavailable clips still need a pilot before full extraction.

## Is the raw lyric text ready for embeddings?

Not without further review. Among 150 longer training texts sampled across the
same strata, the detector estimated **91 English**, **20 Spanish**, and multiple
other languages. These are heuristic sample labels, not verified language ground
truth or whole-dataset proportions. A multilingual encoder or a carefully verified
English-only cohort is needed.

The training audit flagged **592 texts under 20 words**, **299 over 5,000 words**,
**36 with replacement characters**, and **226 with translation/romanization
markers**. These flags are not automatic errors or exclusion rules. No data was
filtered by the feasibility audit.

Repetition is substantial: among development texts with at least 20 words, there
are **8,834 repeated normalized-text groups** covering **33,107 tracks**; **1,245
groups** have at least five distinct titles. Manual title inspection found series
theme/song text attached to numerous spoken-word chapter titles, including children's
audio series. These are lyric-to-track alignment review candidates. Repeated text
does not by itself prove identical recordings or target leakage.

The audit tables contain IDs, group hashes, titles and counts rather than lyric
excerpts. Review `reports/content_feasibility/repeated_lyric_groups.csv` and
`repeated_lyric_tracks.csv` before generating embeddings at scale. The existing
cohort and split have not been silently changed.

## Next implementation

1. Define and validate lyric language/alignment rules, recording exclusions and
   any resulting new cohort version. Refit comparable models if the cohort changes.
2. Benchmark MERT on cached clips and estimate full extraction cost/storage.
3. Cache semantic lyric/audio representations and compare concatenation with
   pooling/fusion. Retain availability controls, common-subset evaluation, repeated-
   text sensitivity checks and the metadata comparator.

## Verification and AI assistance

Eleven focused tests passed across data preparation, train-only encoding, missing
modalities and grouped evaluation. Each neural checkpoint was reloaded and its
predictions reproduced. The executed notebook verifies all run-artifact hashes,
validation membership and recomputed metrics. Audio-audit checks verify sample
membership, unique artists, successful decoding, duration and download limits.
Figures were visually inspected. Codex assisted with code, training, checks and
exploratory summaries; the team should verify methods and own conclusions.
