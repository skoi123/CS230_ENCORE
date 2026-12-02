"""Prepare a label-free 1,000-track development coverage pilot, no AWS calls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
def main(full=False):
    tag = 'stream-full-v1' if full else 'stream-pilot-v1'
    folder = 'aws_mert_stream_full' if full else 'aws_mert_stream_pilot'
    archive_folder = 'encore_stream_full' if full else 'encore_stream_pilot'
    OUT = ROOT/'output'/folder
    job_seconds = 28800 if full else 3600
    worker_seconds = 25200 if full else 1800
    OUT.mkdir(parents=True, exist_ok=True)
    base = ROOT/'output/aws_mert_sagemaker'
    manifest = json.loads((base/'manifest.json').read_text())
    for name in ('role_trust.json', 'role_policy.json', 'sagemaker_cloud.py'):
        shutil.copyfile(base/name, OUT/name)
    splits = pd.read_csv(ROOT/'data/processed/split_manifest.csv')
    expected = hashlib.sha256((ROOT/'data/processed/split_manifest.csv').read_bytes()).hexdigest()
    if expected != manifest['split_manifest_sha256']:
        raise ValueError('Split manifest changed')
    # Hash-based selection is deterministic, independent of labels and URL availability.
    candidates = splits.loc[splits.split.isin(['train','validation'])].copy()
    candidates['order'] = candidates.track_id.map(lambda x: hashlib.sha256(('mert-pilot-230:'+x).encode()).hexdigest())
    picked = candidates.sort_values('order')
    if not full: picked = picked.head(1000)
    urls = pd.read_csv(ROOT/'data/processed/single_artist_tracks.csv.gz',
                       usecols=['track_id','preview_url']).set_index('track_id').preview_url
    manifest['tracks'] = [{'track_id':t, 'preview_url':str(urls.loc[t]) if pd.notna(urls.loc[t]) else ''}
                          for t in picked.track_id]
    manifest.pop('reference_first_window_last_layer_fp16', None)
    manifest['pilot_selection'] = ('All development IDs in SHA256 order' if full else 'First 1000 SHA256(mert-pilot-230:track_id)') + ', development only, no availability/target filtering'
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    picked[['track_id','split']].to_csv(OUT/'pilot_membership.csv', index=False)
    entry = (ROOT/'scripts/aws/sagemaker_entry.py').read_text()
    entry = entry.replace("str(code/'mert_gpu_worker.py')", "str(code/'mert_stream_worker.py')")
    entry = entry.replace("'--model-dir', '/tmp/encore-model', '--audio-dir', '/tmp/encore-audio',", "'--model-dir', '/tmp/encore-model',")
    entry = entry.replace("'--max-seconds', '1800'", f"'--max-seconds', '{worker_seconds}', '--s3-output', 's3://encore-mert-benchmark-461905260955-us-west-2/encore-benchmark/outputs/{tag}'")
    entry = entry.replace('timeout=2100', f'timeout={worker_seconds+300}')
    (OUT/'sagemaker_entry.py').write_text(entry)
    for name in ('mert_gpu_worker.py','mert_stream_worker.py'):
        shutil.copyfile(ROOT/'scripts/aws'/name, OUT/name)
    job = json.loads((base/'training_job.json').read_text())
    job['TrainingJobName'] = 'encore-mert-benchmark-'+tag
    job['StoppingCondition']['MaxRuntimeInSeconds'] = job_seconds
    job['Tags'][1]['Value'] = 'full-development-MERT-extraction' if full else '1000-track-MERT-coverage-pilot'
    job['InputDataConfig'][0]['DataSource']['S3DataSource']['S3Uri'] = f's3://encore-mert-benchmark-461905260955-us-west-2/encore-benchmark/inputs/{tag}/'
    (OUT/'training_job.json').write_text(json.dumps(job, indent=2)+'\n')
    info = {'status':'prepared_not_launched','region':'us-west-2',
            'bucket':'encore-mert-benchmark-461905260955-us-west-2','role_name':'EncoreMertBenchmarkRole','tracks':len(picked),'splits':picked.split.value_counts().to_dict(),
            'max_job_seconds':job_seconds, 'max_compute_at_runtime_limit_usd':job_seconds/3600*.736, 'compute_rate_usd_per_hour':.736,
            'total_allowance_usd_including_previous_benchmark':10,
            'previous_compute_estimate_usd':.07564444444444444,
            'uses_existing_role_policy':True,
            'failure_policy':'Record unavailable or non-30s audio; do not fabricate embeddings.',
            'checkpoint_policy':'Write each data shard then receipt to approved S3 prefix; controller can requeue IDs lacking committed receipts.',
            'file_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.suffix in ('.py','.json') and p.name != 'review.json'}}
    (OUT/'review.json').write_text(json.dumps(info, indent=2))
    with tarfile.open(ROOT/'output'/(archive_folder+'.tar.gz'),'w:gz') as t:
        for p in sorted(OUT.iterdir()): t.add(p,arcname=archive_folder+'/'+p.name)
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true',help='Prepare all development tracks; no AWS calls')
    main(p.parse_args().full)
