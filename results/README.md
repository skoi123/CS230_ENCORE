# Saved results

These are aggregate records from the final experiments. Model weights, predictions and
features are not in Git: they are large, and the features are derived from the dataset.
Every number in the report comes from these files or from `final_report/analysis.json`.

## `encore_final_v1/`: artist-disjoint split (main results)

| File | Contents | Used in the report |
|---|---|---|
| `config.json` | The 22 model families, seeds 230/231/232 and training settings | §4, Appendix D |
| `metrics.jsonl` | One line per development fit (66 fits): validation and train metrics | Table 1, Table 3 |
| `test_lock.json` | Locked model list, reference/primary choice, rationale and SHA-256 of all 27 checkpoints, written **before** test labels were opened | §5.1 |
| `test_receipt.json` | SHA-256 of the saved test predictions and of the lock, written before the labels were read | §5.1 |
| `test_metrics.json` | Test metrics per seed and family, follower-quintile MAE, paired artist-bootstrap Δ vs. the stats MLP | Table 2, §5.1 |
| `test_posthoc_various_artists.json` | Post-hoc sensitivity analysis excluding the "Various Artists" placeholder (284 tracks), chosen after scoring | Table 2 last column, §6 |

## `encore_random_v1/`: random song split (leakage comparison)

| File | Contents | Used in the report |
|---|---|---|
| `config.json`, `metrics.jsonl` | Three models retrained on the same development songs, reshuffled so artists are shared; the test set is untouched | §5 "The artist-leakage gap" |

## How the test set was protected

1. Every model choice was made on validation (`metrics.jsonl`).
2. `scripts/final_evaluation.py --lock` wrote `test_lock.json` with checkpoint hashes.
3. `--score` checked those hashes, saved the test predictions and wrote
   `test_receipt.json`. Only then did it open the separate test-label file.
4. The script refuses to score a run directory a second time.

`python3 tools/summarize_results.py` checks the lock/receipt hashes and the run
inventory, and prints the validation and test table. It needs no dataset or extra packages.
