# ENCORE final-phase plan (Nov 30 → report due Fri Dec 4, 11:59 PM PT)

Final report: ≤5 pages in the course LaTeX template (references, contributions
and appendix excluded). Graded on clarity, relevance to CS230, novelty, and
technical quality/significance. Code is submitted separately on Gradescope and
must be organized and readable.

## What is missing locally

| Input | Where it is | Needed for |
|---|---|---|
| SPD raw CSVs (`SpotGenTrack/`) | Public, Mendeley (CC BY 4.0), ~740 MB | Rebuilding `data/processed` (hash-checked against `results/cohort.json`) |
| Development MERT cache (`training_data.npz`, sha256 `252bd7a0…`, ~8 GB) or the 4,059 shards | Sahil's S3: `s3://encore-mert-benchmark-461905260955-us-west-2/encore-benchmark/` | Every audio model |
| Semantic lyric embeddings | Sahil's AWS job `encore-mert-benchmark-semantic-lyrics-v1` (completion unverified) | Lyric branch. Fallback: re-extract locally on the M3 (~1 h, small model) |
| **Test-split MERT features** | **Never extracted** | The one final test evaluation. ~11.4k clips: ~3–5 h on the M3 or ~15 min on a T4 |

## Work packages

**WP1: Data restore and verification.** Rebuild the cohort, check every hash
and split count against `results/cohort.json`, and reproduce the seed-230
reference MAEs (metadata 8.826, metadata+MERT 8.450, summaries+MERT 8.361)
within 1e-3 before accepting any new numbers.

**WP2: Lyric embeddings.** Import or re-extract the 384-d multilingual SBERT
vectors for train, validation and test, then run the existing artifact
validation (exact text→track mapping, unit norm, risk masks).

**WP3: Main study, validation only, 3 seeds (230/231/232).**
- Proposed model: gated residual fusion + GRL adversary, Huber loss.
- λ sweep ∈ {0.1, 0.3, 1}; ablations: no adversary, no gate, audio only,
  broad lyrics, fixed-average pooling; an MSE variant so the loss doesn't
  confound the comparison with the MSE references.
- References retrained in the same run: metadata MLP, metadata+flags,
  metadata+MERT, summaries+MERT, concat and softmax-gated multimodal.
- Pairwise within-artist objective (already implemented).

**WP4: Remaining baselines.**
- HitMusicNet reimplementation (Martín-Gutiérrez et al. 2020: autoencoder-
  compressed features → MLP) on our features.
- Random track split (artist-overlapping) with the same models, to measure
  the leakage gap against prior work's ~7–9 MAE.

**WP5: Analysis.** Cold-start (lowest follower quintile) results, gate value
vs. followers, t-SNE of h coloured by follower quintile with and without the
adversary, a fresh linear probe for follower quintile on frozen h,
within-artist pair accuracy, predicted-vs-actual plots, and failure examples.

**WP6: Lock and test once.** Freeze the model choice from validation, then
score the test split exactly once: MAE (primary), RMSE, Spearman and
artist-macro MAE, with paired 2,000-resample artist bootstrap CIs against the
metadata MLP.

**WP7: Final report and code.** NeurIPS-template report built from
`milestone/main.tex`, figures under `final_report/figures/`, a contributions
section, and README updates.

## Compute plan

Head training uses cached features (≈8 GB float16), so it runs on the M3 via
MPS with memory-mapped audio. Earlier T4 jobs finished in minutes per family.
Cloud is needed only for test-split MERT extraction if the local run is too
slow, or for the full 3-seed grid if MPS turns out too slow.

## Success criterion (from the proposal)

Beat the metadata-only baseline on unseen test artists with a paired-bootstrap
CI that excludes zero. Report honestly if the residual/adversarial design does
not beat plain concatenation.
