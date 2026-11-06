"""Build a small, label-free EC2 user-data benchmark package locally."""
import base64
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'output/aws_mert_benchmark'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sample = pd.read_csv(ROOT/'reports/content_feasibility/preview_sample.csv').set_index('track_id')
    results = pd.read_csv(ROOT/'reports/content_feasibility/preview_results.csv').set_index('track_id')
    pilot = pd.read_csv(ROOT/'runs/mert_pilot_v1/sample.csv')
    pilot_summary = json.loads((ROOT/'runs/mert_pilot_v1/summary.json').read_text())
    extras = sample.drop(index=pilot.track_id).sample(n=6,random_state=230).index.tolist()
    ids = pilot.track_id.tolist()+extras
    tracks = [{'track_id':track,'preview_url':sample.loc[track,'preview_url'],
        'audio_sha256':results.loc[track,'audio_file_sha256']} for track in ids]
    split = pd.read_csv(ROOT/'data/processed/split_manifest.csv')
    if not set(ids) <= set(split.loc[split.split.eq('train'),'track_id']): raise ValueError('Non-training input')
    with np.load(ROOT/'runs/mert_pilot_v1/embeddings'/(ids[0]+'.npz')) as data:
        reference = base64.b64encode(data['layer_chunk_means'][0,-1].astype('<f2').tobytes()).decode()
    model_files = {k:v for k,v in pilot_summary['model_files_sha256'].items() if k != 'hub_metadata.json'}
    manifest = {'tracks':tracks,'model_revision':pilot_summary['revision'],'model_files_sha256':model_files,
        'split_manifest_sha256':pilot_summary['manifest_sha256'],'development_tracks':int(split.split.ne('test').sum()),
        'reference_first_window_last_layer_fp16':reference,'planning_instance':'g4dn.xlarge',
        'planning_region':'us-east-1','planning_instance_usd_per_hour':0.526,
        'label_fields_included':False}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    worker = (ROOT/'scripts/aws/mert_gpu_worker.py').read_text()
    (OUT/'mert_gpu_worker.py').write_text(worker)
    payload = base64.b64encode(gzip.compress(json.dumps({'manifest':manifest,'worker':worker}).encode(),mtime=0)).decode()
    script = '''#!/bin/bash
set -Eeuo pipefail
mkdir -p /opt/encore
exec >>/var/log/encore-bootstrap.log 2>&1
# An independent timer protects against a stalled installer or worker.
systemd-run --unit=encore-stop-deadline --on-active=2h /sbin/shutdown -h now
finish() {
  status=$?
  if test -f /opt/encore/results/result.json; then
    python3 - <<'RESULT' >/dev/console
import base64,gzip,pathlib
p=pathlib.Path('/opt/encore/results/result.json')
print('ENCORE_RESULT_BEGIN')
print(base64.b64encode(gzip.compress(p.read_bytes())).decode())
print('ENCORE_RESULT_END',flush=True)
RESULT
  else
    echo "ENCORE_JOB_FAILED status=$status" >/dev/console
    tail -c 6000 /var/log/encore-bootstrap.log >/dev/console
  fi
  # Keep the disk for results retrieval; stopped EBS storage still incurs charges.
  /sbin/shutdown -h +1
}
trap finish EXIT
python3 - <<'UNPACK'
import base64,gzip,json,pathlib
bundle=json.loads(gzip.decompress(base64.b64decode('''+repr(payload)+''')))
root=pathlib.Path('/opt/encore')
(root/'manifest.json').write_text(json.dumps(bundle['manifest']))
(root/'mert_gpu_worker.py').write_text(bundle['worker'])
UNPACK
if ! python3 -m venv /opt/encore/venv; then
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv
  python3 -m venv /opt/encore/venv
fi
/opt/encore/venv/bin/pip install --disable-pip-version-check 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu126
/opt/encore/venv/bin/pip install --disable-pip-version-check 'transformers==4.38.2' 'tokenizers==0.15.2' 'numpy==1.26.4' 'scipy==1.13.1' 'soundfile==0.13.1' requests
timeout --signal=TERM 6600 /opt/encore/venv/bin/python /opt/encore/mert_gpu_worker.py --manifest /opt/encore/manifest.json --model-dir /opt/encore/model --audio-dir /opt/encore/audio --output /opt/encore/results --device cuda
'''
    if len(script.encode()) > 16384: raise ValueError('EC2 user data exceeds 16 KiB')
    (OUT/'user_data.sh').write_text(script)
    subprocess.run(['bash','-n',str(OUT/'user_data.sh')],check=True)
    plan = {'status':'prepared_not_launched','instance_type':'g4dn.xlarge','region':'us-east-1',
        'training_clips':len(ids),'max_instance_count':1,'watchdog_hours':2,
        'estimated_gpu_compute_max_usd_at_list_rate':2*0.526,
        'planning_compute_allowance_usd':5,'account_total_credit_reported_usd':100,
        'price_note':'Planning rate from official AWS Linux On-Demand us-east-1 feed; recheck before launch.',
        'shutdown_behavior':'stop','storage_note':'EBS persists after stop and continues billing until cleanup; no account-wide hard spending cap is implemented.',
        'access':'No inbound rules, SSH key, instance IAM role, S3 bucket, public dataset hosting, or AWS credential upload needed for this benchmark.',
        'result_retrieval':'EC2 GetConsoleOutput contains a compressed JSON marker; compact embedding files remain on the stopped volume.',
        'userdata_bytes':len(script.encode()),'worker_sha256':hashlib.sha256(worker.encode()).hexdigest(),
        'prerequisites':['Authenticated AWS Console/CloudShell','Verify EC2 credit applicability and expiration','At least four G/VT On-Demand vCPUs in us-east-1','Existing public subnet and Amazon GPU AMI','Review the concrete launch configuration before creating the instance']}
    (OUT/'launch_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(plan,indent=2))


if __name__ == '__main__':main()
