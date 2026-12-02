# ENCORE: how much does follower count contribute?

A retrained feature-set ablation used the same 53,626 training tracks and 11,316
validation tracks from 5,036 held-out artists as the earlier metadata experiment.
Test data was not evaluated. Three preset MLP configurations were tried for each
feature set, with the same trainer/loss/stopping procedure as before. The chosen
settings were repeated at seeds 230, 231 and 232; seed 230 remains primary.

| Model inputs | Primary validation MAE |
| --- | ---: |
| Constant training median | 13.035 |
| Log followers only | 10.856 |
| Log followers + release year | 10.207 |
| Genres + release year, without followers | 9.386 |
| Full metadata: followers + genres + release year | 8.833 |

Followers alone recover **51.8% of the full metadata model's MAE reduction relative
to the constant median**: `(13.035 - 10.856) / (13.035 - 8.833)`. This is a
particular predictive-error comparison, not a percentage of popularity explained
or a causal attribution. It cannot be added to analogous percentages for other
correlated feature groups.

Removing followers from the full metadata input increases MAE by **0.553 points**,
while adding genres and release year to a follower-only model improves MAE by
**2.024 points**. Thus follower count is useful, but the current model is not
merely a transformation of followers. Genre and release-year information also
supports predictions, and their signal can overlap with follower count.

Preprocessing is the original training-fitted metadata encoder with explicit column
selection. The no-followers model excludes both the follower value and its
missingness indicator. The follower-only model receives exactly one scalar.
Input dimensions/parameter counts differ, and each configuration/checkpoint is
selected on validation; comparisons are exploratory within this MLP search.

Artifacts, predictions, configurations, source snapshots, seed results and paired
artist-bootstrap intervals are in `runs/follower_ablation_v1/`. Model reload checks
passed during training. Independent checks verified artifact hashes, validation IDs,
follower-column exclusion and metrics recomputed from saved predictions.

Followers are observed metadata and may already reflect song success. This
ablation does not establish pre-release predictability or a causal effect.
Codex assisted with code, training, verification and this working summary; the team
should inspect methods and own the report's conclusions.
