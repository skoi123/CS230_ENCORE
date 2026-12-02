#!/bin/zsh
# Supervise local MERT extraction: test split, then development split.
# The worker resumes from verified shards, so a native crash (e.g. in the MP3
# decoder) only costs the in-flight shard. Retries until each summary says completed.
# Usage: run_mert_extractions.sh [test] [development]   (default: both, in that order)
cd "$(dirname "$0")/aws"
wanted=(${@:-test development})
PY=../../.venv-extract/bin/python
for job in "test:../../data/mert_test/test_manifest.json:../../data/mert_test/test" \
           "development:../../data/mert_test/development_manifest.json:../../data/mert_dev"; do
  name=${job%%:*}; rest=${job#*:}; manifest=${rest%%:*}; output=${rest#*:}
  (( ${wanted[(Ie)$name]} )) || continue
  for attempt in $(seq 1 50); do
    if [[ -f $output/extraction_summary.json ]] && grep -q '"status": "completed"' $output/extraction_summary.json; then
      echo "$(date) $name completed"; break
    fi
    echo "$(date) $name attempt $attempt"
    caffeinate -i $PY mert_stream_worker.py --manifest $manifest --output $output \
      --model-dir ../../data/external/mert_pilot --device mps --half --shard-size 16 --batch-size 8 \
      --max-seconds 172800 2>&1 | grep -v -i warning
    echo "$(date) $name exit $?"
    sleep 5
  done
done
