"""Build and verify a lean ENCORE code submission from an explicit file allowlist."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PREFIX='ENCORE_code_submission/'
SCRIPTS=(
    'prepare_data.py','baseline_utils.py','content_utils.py','fit_preprocessing.py',
    'mert_models.py','multimodal_models.py','residual_fusion_models.py','artist_pairs.py',
    'evaluation_metrics.py','encore_data.py','encore_train.py','hitmusicnet.py',
    'final_evaluation.py','encore_analysis.py','semantic_lyric_encoder.py',
    'download_lyric_model.py','download_mert_model.py','extract_lyrics_local.py',
    'build_test_mert_manifest.py','extract_audio.py','run_experiments.py','constant_baseline.py','posthoc_various_artists.py',
)
TESTS=('test_baselines.py','test_preparation.py','test_residual_fusion.py','test_encore_train.py','test_bundle.py')
SECRET=re.compile(rb'(?:AKIA|ASIA)[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{30,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|[?&]X-Amz-Signature=[0-9a-f]{64}')


def source_files(root):
    files=['README.md','requirements.txt','requirements-extraction.txt',
           'configs/mert_model.json','configs/experiments.json',
           'configs/lyric_audit.json','configs/learning_curve.csv','configs/learning_curve_provenance.json']
    files+=['scripts/'+name for name in SCRIPTS]+['tests/'+name for name in TESTS]
    for name in files:
        if not (root/name).is_file() or (root/name).is_symlink():
            raise ValueError('Missing or symlinked submission source: '+name)
    return sorted(set(files))


def verify(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:raise ValueError('Corrupted ZIP member')
        records=archive.infolist(); names=[info.filename for info in records]
        if len(names)!=len(set(names)) or sum(info.file_size for info in records)>50*1024**2:
            raise ValueError('Unexpected duplicate or oversized submission')
        manifest=json.loads(archive.read(PREFIX+'SUBMISSION_MANIFEST.json'))
        expected={PREFIX+name for name in manifest['files']}|{PREFIX+'SUBMISSION_MANIFEST.json'}
        if set(names)!=expected:raise ValueError('Archive membership differs from manifest')
        for name,metadata in manifest['files'].items():
            if Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError('Unsafe member path')
            raw=archive.read(PREFIX+name)
            if len(raw)!=metadata['bytes'] or hashlib.sha256(raw).hexdigest()!=metadata['sha256']:
                raise ValueError('Checksum mismatch: '+name)
            if SECRET.search(raw):raise ValueError('Credential-like material detected in '+name)
    return manifest


def build(root, output):
    payload={name:(root/name).read_bytes() for name in source_files(root)}
    payload['README.md']=(root/'tools/submission_readme.md').read_bytes()
    for name,raw in payload.items():
        if SECRET.search(raw):raise ValueError('Credential-like material detected in '+name)
    manifest=dict(project='ENCORE',scope='Final code pipeline and focused synthetic tests. Report, history, data and weights are excluded.',
        files={name:dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()) for name,raw in payload.items()})
    payload['SUBMISSION_MANIFEST.json']=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.zip.partial')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,raw in sorted(payload.items()):
            info=zipfile.ZipInfo(PREFIX+name,date_time=(2026,12,2,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
            archive.writestr(info,raw)
    verify(temporary);temporary.replace(output)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'deliverables/ENCORE_code_submission.zip')
    parser.add_argument('--verify',type=Path,help='Verify an existing package without rebuilding')
    args=parser.parse_args()
    manifest=verify(args.verify) if args.verify else build(ROOT,args.output)
    print('Verified',len(manifest['files']),'files:',args.verify or args.output)


if __name__=='__main__':main()
