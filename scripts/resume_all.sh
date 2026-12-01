#!/bin/zsh
# Resume everything after a pause: test-set MERT extraction and the validation grid.
# Both resume where they stopped (verified extraction shards; finished fits in metrics.jsonl).
# Logs: data/mert_supervisor.log and runs_grid.log. Keep the Mac plugged in, with Low Power Mode off.
cd "$(dirname "$0")/.."
pmset -g | grep -q 'lowpowermode *1' && echo "WARNING: Low Power Mode is on (jobs run ~10x slower)"
pmset -g batt | grep -q 'Battery Power' && echo "WARNING: running on battery"

nohup scripts/run_mert_extractions.sh test >> data/mert_supervisor.log 2>&1 &

GRID=(metadata_reference summaries_reference summaries_mert_reference summaries_multimodal_concat
  residual_summaries_full residual_summaries_noadv residual_summaries_full@lam=0.3 residual_summaries_full@lam=1
  residual_summaries_nogate residual_summaries_full@loss=mse residual_summaries_audio_full residual_summaries_full@pool=fixed
  hitmusicnet metadata_mert_reference metadata_lyrics metadata_multimodal_concat metadata_multimodal_gated
  residual_metadata_full mert_only pair_pointwise pair_pairwise pair_joint)
nohup caffeinate -i .venv-baseline/bin/python scripts/encore_train.py --save-content --runs $GRID >> runs_grid.log 2>&1 &
echo "Started. Finished fits so far: $(wc -l < runs/encore_final_v1/metrics.jsonl 2>/dev/null || echo 0)"
