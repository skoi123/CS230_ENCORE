"""Construct a continuation manifest from verified committed extraction shards.

The authenticated controller retrieves S3 shard files/receipts; the extraction
role needs no new read access to its output prefix. Retry failures only when
explicitly requested, keeping the original attempted/error records for audit.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def remaining_manifest(manifest_path, receipts_dir, retry_failed=False):
    raw = manifest_path.read_bytes()
    original = json.loads(raw)
    expected_sha = hashlib.sha256(raw).hexdigest()
    wanted = {t['track_id'] for t in original['tracks']}
    attempted, succeeded = set(), set()
    for p in sorted(receipts_dir.glob('shard-*.npz.json')):
        record = json.loads(p.read_text())
        if record['input_manifest_sha256'] != expected_sha:
            raise ValueError('Checkpoint belongs to a different input manifest')
        data = (receipts_dir/record['shard']).read_bytes()
        if hashlib.sha256(data).hexdigest() != record['sha256']:
            raise ValueError('Checkpoint data hash mismatch')
        ids = [r['track_id'] for r in record['records']]
        if len(set(ids)) != len(ids) or not set(ids) <= wanted or attempted.intersection(ids):
            raise ValueError('Invalid or overlapping checkpoint membership')
        good = [r['track_id'] for r in record['records'] if r['status']=='success']
        with np.load(io.BytesIO(data), allow_pickle=False) as cache:
            if cache['track_ids'].tolist() != good:
                raise ValueError('Checkpoint data IDs differ from receipt')
            values = cache['layer_chunk_means']
            if values.shape != (len(good),6,13,768) or not np.isfinite(values).all():
                raise ValueError('Invalid checkpoint feature data')
        attempted.update(ids)
        succeeded.update(good)
    skip = succeeded if retry_failed else attempted
    result = dict(original)
    result['tracks'] = [t for t in original['tracks'] if t['track_id'] not in skip]
    result['resume_provenance'] = {'original_input_manifest_sha256':expected_sha,
        'committed_attempted':len(attempted),'committed_success':len(succeeded),
        'retry_failed':retry_failed,'remaining':len(result['tracks'])}
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--receipts-dir',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--retry-failed',action='store_true')
    a=p.parse_args()
    result=remaining_manifest(a.manifest,a.receipts_dir,a.retry_failed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['resume_provenance']))
