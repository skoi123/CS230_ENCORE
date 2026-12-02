# ENCORE initial preparation findings

This analysis describes the `single_artist_v1` cohort. It does not report trained-model performance.

## Cohort and split

The pipeline joins track artist credits to artist IDs and album IDs to albums with validated many-to-one relationships. All original artist and album keys match. From 101,939 original tracks, it excludes 24,094 collaborations and then removes 1,547 releases under a documented duplicate rule, leaving **76,298 tracks and 33,591 artists**.

The duplicate rule requires matching artist, nonempty preview asset, normalized title and exact duration. The representative is the smallest track ID; neither the label nor input availability influences that choice. Removed IDs and their representatives are saved in `data/processed/duplicate_map.csv`. The rule is a practical first pass; audio fingerprints have not verified full-recording identities.

Thirteen shared-preview groups cross artist IDs. All linked artists are kept together, yielding 33,578 independent splitting components. With seed 230:

| Split | Tracks | Artists |
| --- | ---: | ---: |
| Train | 53,626 | 23,517 |
| Validation | 11,316 | 5,036 |
| Test | 11,356 | 5,038 |

No artist, split component, retained track ID, representative track ID or known shared preview asset crosses partitions. This check does not rule out unknown duplicate recordings under different URLs. There are 166 retained tracks in shared-preview groups whose differences prevent collapse under the strict duplicate rule; they remain confined to their components.

The source hashes, code hash, seed, NumPy/pandas versions, output hashes and feature allowlists are in `data/processed/preparation_metadata.json`. Changed inputs or splitting code require an explicit rebuild, so later experiments can reference one fixed manifest.

## What the training data shows

- Popularity has mean **39.27**, median **40**, and standard deviation **16.69**. These provide the training constants for upcoming mean/median baselines; they are not validation errors.
- Observed followers and recorded popularity have **Spearman correlation 0.558**, calculated across training tracks. This supports making metadata a serious baseline. It does not establish causal influence, pre-release information, or the performance of a fitted model. Repeated artists contribute multiple observations.
- **85.48%** of training tracks have lyric text after known missing markers are masked; **79.19%** have complete precomputed lyric summaries. Thus a lyrics-only complete-case cohort would change the population substantially. Report common-cohort and missing-modality comparisons separately.
- **99.98%** of training tracks have finite precomputed audio summaries, while all have Spotify descriptors and a preview URL. Precomputed features make a low-cost first audio experiment feasible. Live audio availability remains unknown.
- Training release years span **1923–2019**, with a visible concentration in recent releases. Use release year; the label snapshot timestamp is not verified, so true release age is unavailable.
- Artist contributions are highly unequal. Report artist-macro MAE alongside ordinary track MAE to expose whether results are dominated by artists with many songs.

## Feasibility of the within-artist experiment

After the duplicate rule, **8,666 training artists** have at least two tracks, covering **38,775 tracks** and **331,527 possible unordered pairs**. About **8.74%** of those pairs have tied popularity labels. On validation artists, there are **1,903 eligible artists** and **70,200 possible pairs**.

The training same-artist/same-album subset covers **18,847 tracks**, with **61,930 pairs**; **24.77%** have tied labels. Its ranking evaluation must state tie handling and its narrower coverage. Sample or cap training pairs per artist instead of letting every prolific artist contribute quadratically many observations.

## Remaining data decisions

All languages are retained. Lyric language, truncation and general boilerplate are not yet assessed; `text_present` is an availability flag, not a quality certification. The full retained cohort includes **1,454 recordings longer than ten minutes**, and initial candidate inspection found spoken-word and ambient/noise titles. Duration alone does not justify deletion. Decide and document whether the target population includes these recordings before applying a music-only rule.

Preview checks and audio fingerprints remain outstanding. The current cohort is ready for initial metadata and precomputed-feature baselines, with these scope limitations recorded. A later filtering change should produce a reviewed new cohort and rerun comparable baselines.

## Validation completed

Five focused tests passed: transitive artist grouping, target-independent duplicate selection with version preservation, input-order-independent splitting, rejection of artist leakage, and missing-marker/URL normalization. Saved-table checks passed for mask behavior, missing-value conversion, feature completeness, target bounds, IDs and representative references. All seven notebook code cells executed successfully. Figures were visually inspected. No test-set label summary or model score was produced.
