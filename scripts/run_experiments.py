"""Portable launcher for the recorded experiment grid; never launches cloud resources."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/experiments.json')
    parser.add_argument('--out',default='encore_reproduction_v1')
    parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    if args.out in ['encore_final_v1','encore_random_v1'] or (ROOT/'runs'/args.out/'test_lock.json').exists():
        parser.error('Choose a fresh output name; published and test-locked runs are preserved.')
    command=[sys.executable,str(ROOT/'scripts/encore_train.py'),'--out',args.out,
             '--device',args.device,'--split',config.get('split','artist'),
             '--random-seed',str(config.get('random_seed',230)),
             '--seeds',*[str(seed) for seed in config['seeds']], '--runs',*config['runs']]
    if config.get('save_content'):command.append('--save-content')
    print(shlex.join(command),flush=True)
    if not args.dry_run:subprocess.run(command,cwd=ROOT,check=True)


if __name__=='__main__':main()
