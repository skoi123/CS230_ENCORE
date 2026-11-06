"""Verify and import the larger extraction pilot, including every shard."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from import_sagemaker_result import unpack_regular

ROOT = Path(__file__).resolve().parents[2]


def main(archive, output):
    outer = unpack_regular(archive.read_bytes(), max_bytes=250*1024*1024)
    if set(outer) != {'model.tar.gz','job_description.json'}:
        raise ValueError('Expected model archive plus AWS receipt')
    receipt = json.loads(outer['job_description.json'])
    if receipt['TrainingJobStatus'] != 'Completed':
        raise ValueError('Job did not complete')
    job = json.loads((ROOT/'output/aws_mert_stream_pilot/training_job.json').read_text())
    for key in ('TrainingJobName','RoleArn','ResourceConfig','StoppingCondition'):
        if receipt[key] != job[key]: raise ValueError('AWS configuration mismatch: '+key)
    files = unpack_regular(outer['model.tar.gz'], max_bytes=250*1024*1024)
    summary = json.loads(files['extraction_summary.json'])
    raw_manifest = (ROOT/'output/aws_mert_stream_pilot/manifest.json').read_bytes()
    manifest = json.loads(raw_manifest)
    if (summary['status'] != 'completed' or summary['device'] != 'cuda' or
        summary['input_manifest_sha256'] != hashlib.sha256(raw_manifest).hexdigest() or
        summary['split_manifest_sha256'] != manifest['split_manifest_sha256'] or
        summary['model_revision'] != manifest['model_revision']):
        raise ValueError('Extraction scope/model/input mismatch')
    if [r['track_id'] for r in summary['records']] != [r['track_id'] for r in manifest['tracks']]:
        raise ValueError('Not every requested track was accounted for in order')
    successful_ids, all_records, pooled_layers = [], [], []
    expected_files = {'extraction_summary.json','pooled_features.npz'}
    for shard in summary['shards']:
        name = shard['shard']
        expected_files.update((name,name+'.json'))
        if hashlib.sha256(files[name]).hexdigest() != shard['sha256']:
            raise ValueError('Shard hash mismatch')
        if json.loads(files[name+'.json']) != shard:
            raise ValueError('Shard receipt mismatch')
        if shard['input_manifest_sha256'] != summary['input_manifest_sha256']:
            raise ValueError('Shard belongs to another manifest')
        good = [r['track_id'] for r in shard['records'] if r['status']=='success']
        with np.load(io.BytesIO(files[name]), allow_pickle=False) as d:
            values = d['layer_chunk_means']
            if (d['track_ids'].tolist() != good or values.shape != (len(good),6,13,768)
                or values.dtype != np.float16 or not np.isfinite(values).all()):
                raise ValueError('Invalid shard contents')
            np.testing.assert_array_equal(d['chunk_offsets_seconds'], np.arange(6)*5)
            pooled_layers.extend(values.astype(np.float32).mean(axis=1).astype(np.float16))
        successful_ids.extend(good)
        all_records.extend(shard['records'])
    if set(files) != expected_files or all_records != summary['records']:
        raise ValueError('Archive file set or records differ from committed shards')
    with np.load(io.BytesIO(files['pooled_features.npz']), allow_pickle=False) as d:
        if d['track_ids'].tolist() != successful_ids:
            raise ValueError('Pooled feature IDs differ')
        np.testing.assert_array_equal(d['layer_means'], np.asarray(pooled_layers,dtype=np.float16).reshape(-1,13,768))
    if len(successful_ids) != summary['success'] or len(all_records) != summary['attempted']:
        raise ValueError('Summary counts differ')
    output.mkdir(parents=True, exist_ok=True)
    for name,data in files.items():
        p = output/name
        if p.exists() and p.read_bytes() != data:
            raise ValueError('Refusing to overwrite existing artifact: '+name)
        p.write_bytes(data)
    (output/'job_description.json').write_bytes(outer['job_description.json'])
    errors = {}
    for r in all_records:
        if r['status']!='success':
            reason=r.get('error',r['status']);errors[reason]=errors.get(reason,0)+1
    seconds = summary['elapsed_seconds']
    result = {k:summary[k] for k in ('status','gpu_name','requested','attempted','success','failed',
              'audio_prepare_seconds','inference_seconds','checkpoint_upload_seconds','elapsed_seconds')}
    result.update(job_name=receipt['TrainingJobName'], billable_seconds=receipt['BillableTimeInSeconds'],
        estimated_compute_usd=receipt['BillableTimeInSeconds']/3600*.736,
        cumulative_compute_usd=(receipt['BillableTimeInSeconds']+370)/3600*.736,
        success_rate=summary['success']/summary['attempted'], errors=errors,
        sequential_worker_projection_hours_64942_tracks=seconds/summary['attempted']*64942/3600,
        projection_limits='Pilot worker elapsed extrapolation only; includes one-time model preparation and observed failures, excludes image startup and final job upload; not a guaranteed full-run duration.',
        verified_shards=len(summary['shards']),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    (output/'verified_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'runs/aws_mert_stream_pilot_v1')
    a=p.parse_args();main(a.archive,a.output)
