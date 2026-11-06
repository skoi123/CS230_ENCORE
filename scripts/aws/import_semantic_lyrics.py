"""Import a completed lyric extraction after full identity, shard and mapping checks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from import_sagemaker_result import unpack_regular

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
from semantic_artifacts import validate_embeddings, validate_shards


def main(archive, output):
    outer = unpack_regular(archive.read_bytes(), max_bytes=200*1024**2)
    if set(outer) != {'model.tar.gz', 'job_description.json'}:
        raise ValueError('Unexpected archive')
    receipt = json.loads(outer['job_description.json']); base = ROOT/'output/aws_semantic_lyrics'
    plan = json.loads((base/'training_job.json').read_text())
    config = json.loads((base/'training_config.json').read_text())
    if receipt['TrainingJobStatus'] != 'Completed':
        raise ValueError('Job is not completed')
    for key in ('TrainingJobName', 'RoleArn', 'ResourceConfig', 'StoppingCondition', 'AlgorithmSpecification'):
        if receipt[key] != plan[key]:
            raise ValueError('Job configuration differs: '+key)
    if {c['ChannelName']:c['DataSource'] for c in receipt['InputDataConfig']} != {c['ChannelName']:c['DataSource'] for c in plan['InputDataConfig']}:
        raise ValueError('Input sources differ')
    for name, expected in config['input_sha256'].items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Local reviewed input changed: '+name)
    files = unpack_regular(outer['model.tar.gz'], max_bytes=200*1024**2)
    summary = json.loads(files['extraction_summary.json'])
    expected = {'embeddings.npz', 'extraction_summary.json'} | {r['shard']+suffix for r in summary['shards'] for suffix in ('', '.json')}
    if set(files) != expected:
        raise ValueError('Unexpected output files')
    ids = dict(np.load(base/'development_ids.npz', allow_pickle=False))
    data = validate_embeddings(files['embeddings.npz'], summary, ids, config)
    count = validate_shards(files, data, summary, (base/'texts.jsonl.gz').read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    for name, content in dict(files, **{'job_description.json':outer['job_description.json']}).items():
        target = output/name
        if target.exists() and target.read_bytes() != content:
            raise ValueError('Refusing changed artifact: '+name)
        target.write_bytes(content)
    result = dict(status='verified', tracks=summary['tracks'], available=summary['available'],
        low_risk=summary['low_risk'], unique_exact_texts=count, dimension=384, test_scored=False,
        model=summary['model'], model_revision=summary['model_revision'],
        billable_seconds=receipt['BillableTimeInSeconds'], estimated_compute_usd=receipt['BillableTimeInSeconds']/3600*.736,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        embeddings_sha256=summary['embeddings_sha256'],
        checks=['Reviewed job and input identity', 'All shard hashes and receipts', 'Every track-to-exact-text vector mapping',
                'Train/validation IDs and artist separation', 'Finite unit-norm embeddings, missing-text zero padding, chunk coverage'],
        limitation='Extraction quality checks do not establish lyric accuracy or predictive benefit.')
    (output/'verified_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'runs/semantic_lyrics_v1')
    args = parser.parse_args(); main(args.archive, args.output)
