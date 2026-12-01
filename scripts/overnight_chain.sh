#!/bin/zsh
# After the validation grid: random-split leakage runs, analysis, then rebuild the
# bundle with test MERT (only once extraction is complete). Does NOT lock or score test.
cd "$(dirname "$0")/.."
GRID_PID=$1
while kill -0 $GRID_PID 2>/dev/null; do sleep 60; done
echo "=== grid done $(date) ==="
caffeinate -i .venv-baseline/bin/python scripts/encore_train.py --split random --out encore_random_v1 \
  --runs metadata_reference summaries_mert_reference residual_summaries_full || echo "RANDOM SPLIT FAILED"
echo "=== random split done $(date) ==="
.venv-baseline/bin/python scripts/encore_analysis.py || echo "ANALYSIS FAILED"
echo "=== analysis done $(date) ==="
until grep -q '"completed"' data/mert_test/test/extraction_summary.json 2>/dev/null; do sleep 120; done
.venv-baseline/bin/python scripts/encore_data.py --mert data/sahil_cache/mert-cache-v1 data/mert_test/test || echo "BUNDLE REBUILD FAILED"
echo "=== bundle rebuilt $(date) ==="
