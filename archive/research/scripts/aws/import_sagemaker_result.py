"""Validate a downloaded SageMaker receipt and MERT benchmark artifact."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def unpack_regular(data, max_bytes=10*1024*1024):
    files = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        for member in archive:
            if member.isdir():
                continue
            name = member.name.removeprefix('./')
            if not member.isfile() or '/' in name or name in ('.', '..') or name in files:
                raise ValueError('Unexpected archive member: '+member.name)
            total += member.size
            if total > max_bytes:
                raise ValueError('Archive exceeds benchmark size limit')
            files[name] = archive.extractfile(member).read()
    return files


def main(path, output):
    outer = unpack_regular(path.read_bytes())
    if set(outer) != {'model.tar.gz', 'job_description.json'}:
        raise ValueError('Expected SageMaker receipt and model archive')
    receipt = json.loads(outer['job_description.json'])
    if receipt['TrainingJobStatus'] != 'Completed':
        raise ValueError('SageMaker job did not complete')
    plan = json.loads((ROOT/'output/aws_mert_sagemaker/training_job.json').read_text())
    for field in ('TrainingJobName', 'RoleArn', 'ResourceConfig', 'StoppingCondition'):
        if receipt[field] != plan[field]:
            raise ValueError('SageMaker configuration mismatch: '+field)
    if receipt['AlgorithmSpecification']['TrainingImage'] != plan['AlgorithmSpecification']['TrainingImage']:
        raise ValueError('Unexpected training image')
    files = unpack_regular(outer['model.tar.gz'])
    result = json.loads(files['result.json'])
    manifest = json.loads((ROOT/'output/aws_mert_sagemaker/manifest.json').read_text())
    if result['status'] != 'success' or result['device'] != 'cuda':
        raise ValueError('Expected a successful CUDA result')
    if (result['tracks'] != len(manifest['tracks']) or result['windows'] != 72 or
        result['manifest_sha256'] != manifest['split_manifest_sha256'] or
        result['model_revision'] != manifest['model_revision'] or
        result['local_reference_cosine'] < .999):
        raise ValueError('Benchmark identity/reference mismatch')
    expected = {'result.json'} | {t['track_id']+'.npz' for t in manifest['tracks']}
    if set(files) != expected:
        raise ValueError('Unexpected benchmark artifact files')
    for track in manifest['tracks']:
        with np.load(io.BytesIO(files[track['track_id']+'.npz']), allow_pickle=False) as data:
            means = data['layer_chunk_means']
            if means.shape != (6, 13, 768) or means.dtype != np.float16 or not np.isfinite(means).all():
                raise ValueError('Invalid cached embeddings')
            np.testing.assert_array_equal(data['chunk_offsets_seconds'], np.arange(6)*5)
    selected = result['selected']
    if selected['minimum_cosine_vs_float32'] < .999 or selected['clips_per_second'] <= 0:
        raise ValueError('Invalid selected configuration')
    billable = receipt['BillableTimeInSeconds']
    summary = {
        'job_name': receipt['TrainingJobName'], 'status': 'Completed',
        'gpu': result['gpu_name'], 'tracks': result['tracks'],
        'billable_seconds': billable, 'compute_rate_usd_per_hour': .736,
        'estimated_benchmark_compute_usd': billable/3600*.736,
        'budget_allowance_usd': 10, 'selected': selected,
        'local_reference_cosine': result['local_reference_cosine'],
        'estimated_development_inference_hours': result['estimated_development_inference_hours'],
        'estimated_development_compute_usd_inference_only': result['estimated_development_compute_usd_inference_only'],
        'limits': '12-clip frozen inference benchmark; full-run downloads, setup, failures and storage/logs excluded from compute projections. No popularity model trained.',
        'download_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        dest = output/('embeddings/'+name if name.endswith('.npz') else name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError('Refusing to overwrite different artifact: '+str(dest))
        dest.write_bytes(data)
    (output/'job_description.json').write_bytes(outer['job_description.json'])
    (output/'verified_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--output', type=Path, default=ROOT/'runs/aws_mert_sagemaker_v1')
    a = p.parse_args()
    main(a.archive, a.output)
