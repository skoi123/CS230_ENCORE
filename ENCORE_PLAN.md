# ENCORE working plan

Reviewed November 3, 2026. This is a planning document, not a report for submission. Proposed experiments below are recommendations, not implemented methods or results.

## Starting point

The local two-page proposal was read in full. It proposes MERT and sentence-transformer representations, metadata and gated fusion, plus an optional follower adversary. The updated research question is stronger than some claims in the proposal:

> Do audio and lyrics improve prediction of recorded Spotify popularity beyond observed artist metadata, including on artists absent from training?

Suggested title: **ENCORE: Audio and Lyrics for Popularity Prediction Beyond Artist Metadata**. Keep the same project topic while avoiding the implication that unseen artists are newly established artists.

## Verified local data

Run `python scripts/audit_data.py` to reproduce `reports/data_audit.json`. The script reads original files without modifying them. It checks key uniqueness, validates many-to-one joins, parses every artist list, constructs collaboration components, and checks feature coverage and missing-value signals.

All supplied raw counts reproduced:

| Quantity | Count |
| --- | ---: |
| Tracks / artist records / albums | 101,939 / 56,129 / 75,511 |
| Single-artist tracks / collaborations | 77,845 / 24,094 |
| Artists in the single-artist subset | 33,591 |
| Artists with at least two single-artist tracks | 12,553 |
| Tracks belonging to those artists | 56,807 |
| Single-artist, same-album groups with at least two tracks | 8,117 |
| Tracks in those album groups | 27,516 |
| Tracks in the largest artist collaboration component | 34,045 |

These counts precede language filtering, deduplication, and modality quality checks. They are not final training sample sizes.

Additional findings:

- No duplicate track, artist, or album IDs; all credited artist IDs and album IDs match the respective tables. All target values are present and within 0–100; observed maximum is 97.
- Followers are present and nonnegative for every single-artist track; 15,142 such tracks have empty genre lists.
- Raw lyrics have 799 blanks and 14,686 literal `-99` values. Instrumental markers and other short strings require separate handling. Shortness alone does not establish invalidity.
- Precomputed lyrics: 94,954 rows, including 15,534 rows whose six features are all `-1`; 6,985 tracks have no lyric feature row. These summaries are not sentence-transformer embeddings.
- Precomputed audio: 101,909 rows with 207 numeric features; 30 tracks have no row. These summaries are not MERT embeddings or temporal frame features.
- 2,024 groups, covering 4,235 tracks, share a preview asset URL after removal of query parameters. Another candidate check finds 8,548 tracks in repeated normalized-title/credited-artist groups. These signals overlap and are not proof of identical recordings; do not add the counts or delete tracks automatically.
- Every track has a nonblank preview URL. Network access and successful audio decoding have not been tested.
- Album dates have day precision for 69,620 records, year precision for 5,846, and month precision for 45. The label collection timestamp remains unknown.

## Decisions to resolve before splitting

1. Build a canonical joined track table. Join `artists_id` to artist `id` and `album_id` to album `id`. Do not use the artist or album tables' example `track_id` fields as complete relationships.
2. Keep the historical song popularity target on its original 0–100 scale. Exclude artist popularity, playlist identity, and raw artist/track identifiers from predictors. Keep identifiers only for joins, splitting, and evaluation.
3. Start with single-artist tracks. Resolve repeated recordings using shared preview assets, titles, durations and, where feasible, audio fingerprints. Keep distinct live versions/remixes unless identity is established. Record ambiguous cases. If a verified recording links multiple artists, keep the artist/recording connected component together or exclude the conflicting cases under a documented rule.
4. Audit lyric sentinel values, boilerplate, language, and truncation. Record why each sample is missing or excluded. Decide whether English-only coverage is sufficient before imposing the filter; a multilingual model is an alternative.
5. Sample preview URLs with a fixed seed and stratify the check by popularity and follower bins. Record HTTP status, content type, successful decode, sample rate, duration, and audio hash. This is still outstanding. Do not launch a full audio download until the small feasibility check succeeds.
6. Prefer release year to an asserted age at collection. If a publication-date proxy is used, name it explicitly and assess sensitivity. Followers are contemporaneous observed metadata, not demonstrated pre-release reputation.
7. Freeze a deterministic 70/15/15 split of artists (or merged components if necessary); song percentages will differ. Save track IDs, group IDs, seed, data hash, filtering version, and split membership. Verify all artist and recording overlaps are zero. Fit vocabularies, imputation, scaling, PCA and supervised transformations on training data only.

## Experiment ladder

Use the same eligible tracks and partitions for each paired model comparison. Give separate results for the broad missing-modality cohort and a common complete-modality cohort, with coverage reported.

| Priority | Model | Purpose |
| --- | --- | --- |
| 1 | Training median and training mean | Check pipeline and metrics |
| 1 | Metadata ridge / tree baseline | `log1p(followers)`, genres, release year; establish a credible comparator |
| 1 | Metadata MLP | Neural comparator with the same input fields |
| 1 | Audio descriptor or precomputed-feature MLP | Low-cost content baseline; label representation accurately |
| 1 | Content plus metadata MLP | First direct test of added predictive value |
| 2 | Frozen lyric embeddings + trainable head | Establish whether semantic lyric features add value |
| 2 | Cached MERT + trainable pooling/head | Establish whether learned audio representations add value |
| 2 | Audio + lyrics, with/without metadata | Separate modality contribution from joint gains |
| 3 | Gated fusion vs concatenation | Test architecture after representations and split work |
| 3 | Cross-fitted residual model | More explicit test of incremental content prediction |
| 3 | Within-artist pair objective | Complement absolute-score regression with artist control |
| Optional | Follower adversary / exact HitMusicNet reproduction | Pursue only after core comparison works |

The neural heads, pooling and fusion provide actual training work even when encoders are frozen. Keep a written record of trainable parameters, losses, optimizer, learning rate, dropout, batch size, seeds, early stopping and compute budget. Start with Huber or MSE, select on validation MAE, and apply the same selection budget to competing approaches. Do not keep changing methods based on test scores.

For sentence-transformer attention pooling, retain multiple chunk or sentence embeddings. A single pooled lyric vector cannot support meaningful attention across lyric segments. Similarly, random temporal crops require cached MERT frames/chunks; a mean-pooled vector cannot be cropped in time. The MERT model card specifies 24 kHz input; preserve model/version, resampling and chunking information in cache metadata. Low-level audio summaries need a separate projection branch and explicit availability masks if used as a fallback.

## Residual and within-artist experiments

**Joint fusion:** `prediction = metadata(m) + gate(m) * content(h)` is a parameterization. When trained jointly it does not force metadata to explain everything it can first, nor make content independent of reputation. Report it as gated fusion, not a guarantee of isolation.

**Cross-fitted residuals:** Within the training partition, use grouped folds by artist. Fit each metadata model using only the other folds; create residuals `r_i = y_i - metadata_OOF(m_i)`. Preprocessing and any metadata tuning must respect those folds too. Train content to predict these residuals. Refit the metadata model on the full training partition, then evaluate the sum of metadata and content predictions on validation artists. This reduces in-sample residual overfitting, but still does not remove every reputation proxy from content or establish a causal effect. Keep the final test partition unused until model choices are locked.

**Within artist:** Train a content score `s` using differences `(y_i - y_j) - (s_i - s_j)` for songs by the same artist. A shared additive artist intercept cancels; time-varying promotion, release timing and other song-level confounding do not. Sample artists uniformly and then pairs, or cap pairs per artist so prolific artists do not dominate. All songs for an evaluation artist remain held out together. Run same-album pairs as a sensitivity analysis; report the narrower coverage and the prevalence of tied labels.

## Evaluation protocol

- Absolute-score metrics: MAE, RMSE, Spearman, and artist-macro MAE (compute each artist's mean absolute error, then average artists equally).
- Main comparison: define `delta_MAE = MAE(metadata) - MAE(content+metadata)`; positive favors the combined model. Bootstrap held-out artists with replacement, including all their tracks and preserving repeated selections and paired predictions. Report a confidence interval for the delta. Do not bootstrap tracks independently.
- Pair evaluation: primary ranking accuracy on unequal-label pairs; explicitly define predicted-score ties (for example, half credit), exclude target ties from the main accuracy and report their proportion separately. Report artist-macro pair accuracy and cluster uncertainty by artist.
- Report multiple training seeds where feasible; a bootstrap interval for one fitted model does not capture training randomness.
- Inspect validation errors across follower bins, target popularity, release year, lyric/audio availability and language. Define bins on training data. Name low-follower groups accurately; they do not establish newcomer status.
- A deduplicated random-track split is an optional diagnostic of split sensitivity. Differences include distribution shift as well as possible artist memorization; avoid calling the whole difference a measured leakage effect.

## Suggested schedule

**November 3–4:** Agree on the corrected question, finish quality checks and recording rules, freeze the cohort and split, and run constant/metadata baselines.

**November 5–6:** Train a small content MLP and combined model with available features; add lyric embeddings if feasible. Save validation predictions, learning curves and failure examples.

**November 7–8:** Compare models on validation artists, quantify content availability and errors, and assemble the team's own interpretation and remaining-work list.

**November 9–10:** Prepare and check the milestone in the official course template. Report actual completed experiments separately from proposed experiments.

**November 11–22:** Add MERT only if preview feasibility is established; compare fusion approaches and cross-fitted residuals. Get TA feedback on priorities.

**November 23–30:** Complete within-artist analysis, selected ablations and robustness checks; lock model choices before final testing.

**December 1–4:** Run final held-out evaluation, paired artist bootstrap, reproducibility review, and team-authored report analysis. Prepare readable code and contributions/AI disclosures.

**December 5–9:** Build the poster and rehearse the research question, strongest result, methodological limitation and failure example.

## Course sources and remaining administrative checks

The public [project page](https://cs230.stanford.edu/project/), [course home](https://cs230.stanford.edu/), [syllabus](https://cs230.stanford.edu/syllabus/), and [FAQ](https://cs230.stanford.edu/faq/) were consulted through indexed web results. Live direct fetches were intermittently unsuccessful. The current project page gives explicit 2026 deadlines; older section and alternate Stanford-hosted pages conflict. Ed/Gradescope announcements and template files have not been accessed. Retrieve the actual milestone/final templates and check submission entries, poster upload deadline, location, and current mentor-meeting expectations there. Do not substitute an older template without checking. No submission or contact with course staff has been made.

Course project AI policy allows coding/debugging, research and editing assistance; the team's core analysis and conclusions must be its own. Maintain a disclosure log of tools and tasks. Codex assisted with course-requirement research, proposal review, exploratory audit/preparation code, experiment planning, metadata baseline training and results verification. No submission report has been generated.

## Research sources checked

- [SPD version 1](https://data.mendeley.com/datasets/4m2x4zngny/1): publication date June 30, 2019 and CC BY 4.0. Publication does not verify the collection timestamp.
- [Spotify track reference](https://developer.spotify.com/documentation/web-api/reference/get-several-tracks): popularity reflects plays and their recency; duplicate track releases may have separate scores. Treat the historical CSV as the target source.
- [MERT-v1-95M model card](https://huggingface.co/m-a-p/MERT-v1-95M): input sample rate and representation details; not run locally.
- [GAMENet](https://arxiv.org/abs/2512.06259) and [Lyrics Matter](https://arxiv.org/abs/2512.05508): proposal titles/authors were verified against their abstracts. The full methods, split procedures and numerical comparability of the proposal's claimed 0.07–0.09 MAE range have not been audited. Do not cite that range as a comparable artist-disjoint benchmark until checked.

## Completion state

Completed: course website review, full proposal reading and visual inspection, reproducible raw audit, and planning. The initial preparation pipeline now joins the single-artist tables, masks missing lyric values, applies a documented metadata-based duplicate rule, and freezes a seeded split of artist/shared-preview components. It retains 76,298 tracks from 33,591 artists; 1,547 releases are removed under that rule. Train/validation/test contain 53,626 / 11,316 / 11,356 tracks. All artist and known shared-preview overlap checks pass. The executed exploratory notebook and artifact guide are described in `README.md`.

Metadata baselines are now complete: training median/mean, ridge, histogram gradient boosting and a PyTorch MLP. Validation MAE is 13.035 / 13.062 / 9.497 / 9.025 / 8.833 respectively. The MLP configuration is stable across three seeds (MAE 8.821–8.845). Models, preprocessing, configurations, predictions, four metrics and paired artist-bootstrap intervals are saved under `runs/metadata_baselines_v1`. See `reports/metadata_baseline_findings.md` and `notebooks/02_metadata_baselines.ipynb`. These are validation-selected development results; test data has not been scored.

The first supplied-feature content comparison and feasibility checks are also complete. Combined metadata/audio/lyric-statistic MLP validation MAE is 8.424 versus metadata-only 8.833; audio plus metadata reaches 8.455, and incremental lyric-statistic benefit remains uncertain. All 60 sampled preview URLs downloaded and decoded. A 150-text language sample is multilingual; repeated lyric text and suspected alignment issues require review. See `reports/content_baseline_findings.md` and `notebooks/03_content_baselines_and_feasibility.ipynb`. These are validation-selected results; no test evaluation or transformer embedding extraction has occurred.

Outstanding: validated lyric alignment/language rules, audio-fingerprint verification of recording identities, decisions about spoken-word/ambient recordings, MERT extraction benchmark and full audio coverage, semantic embedding extraction, content/fusion architecture comparisons, locked test evaluation and submission artifacts. The initial split is locked for its present cohort rules; subsequent filtering changes require a reviewed new cohort version.

The MERT extraction benchmark is now complete on six cached training clips using
the frozen 95M checkpoint. It succeeds on Apple GPU at about 0.92 seconds of
inference per 30-second clip. End-to-end cached extraction projects to roughly
20–30.5 hours for development data from this small pilot; full extraction was not
launched. Current-model diagnostics also now include train/validation metrics,
subgroup/calibration checks and within-artist ranking. Global MAE improves, but
within-artist ranking benefit remains uncertain. See `reports/current_model_review.md`
and `notebooks/04_mert_pilot_and_model_review.ipynb`. MERT-based popularity training,
pairwise-loss training, lyric quality decisions and final test evaluation remain open.

November 5 AWS update: the 12-clip frozen MERT benchmark completed on a SageMaker
T4 in Oregon, using existing training quota rather than waiting for EC2 approval.
Float16 batch-eight inference reached 12.568 clips/second with reference checks
passing. Development inference alone projects to 1.435 hours/$1.056; downloads,
setup, failures and storage are excluded. Benchmark compute was 370 billable
seconds, approximately $0.07564 before credits/ancillary costs, under the approved
$10 allowance. Compute has ended; results, logs and the scoped role remain.
See `reports/aws_mert_benchmark_findings.md`. Full extraction requires a resumable
streaming worker and coverage/failure handling; no full-data job was launched.

The streaming worker and continuation-manifest controller are now implemented
and locally verified. A 1,000-track coverage pilot completed on SageMaker with
994 successful features and six audio-policy failures; all 63 shards verified.
Full extraction of all 64,942 development tracks launched at 5:17 PM Pacific on
November 5, with an eight-hour managed runtime limit and the $10 allowance.
The measured pilot worker time projects about 4.2 hours, including downloads and
preprocessing but excluding final job startup/upload; full completion is pending.
A trainable MERT layer/window pooling and regression
branch is implemented with masking/gradient tests, but has not been fitted.
See `reports/mert_streaming_plan.md` for exact scope and audio/failure policies.
See `reports/mert_stream_pilot_findings.md` for verified pilot results and the
full-run resource/output record. MERT popularity heads have not been fitted.

Latest November 5 update: full development extraction completed at 9:27 PM Pacific
with 64,662 successes / 64,942 attempts. Failures were 277 audio-policy/waveform
cases and three HTTP 404s. Audio-hash auditing found no train/validation overlap.
Completed GPU compute totals approximately $3.2425 before credits/ancillary costs.
The first eight-family head comparison is launched as
`encore-mert-benchmark-heads-v1`, using the existing role and T4, with a two-hour
managed limit (at most $1.472 runtime compute). It validates all 4,059 binary
shards before fitting and uses train/validation only. Results are pending;
no MERT predictive gain is established. See `reports/mert_full_extraction_findings.md`.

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
