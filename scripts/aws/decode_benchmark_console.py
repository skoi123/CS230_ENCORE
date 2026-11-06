"""Decode ENCORE's result marker from an EC2 system-log text file."""
import argparse
import base64
import gzip
import json
import re
from pathlib import Path


def decode(text):
    match = re.search(r'ENCORE_RESULT_BEGIN\s+([A-Za-z0-9+/=\s]+?)\s+ENCORE_RESULT_END',text)
    if not match: raise ValueError('No complete result marker in console output')
    payload = base64.b64decode(re.sub(r'\s+','',match.group(1)),validate=True)
    report = json.loads(gzip.decompress(payload))
    if report.get('status') != 'success' or report.get('device') != 'cuda':
        raise ValueError('Output is not a successful CUDA benchmark')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('console_file',type=Path)
    parser.add_argument('--output',type=Path,default=Path('runs/aws_mert_benchmark/result.json'))
    args = parser.parse_args()
    result = decode(args.console_file.read_text())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
