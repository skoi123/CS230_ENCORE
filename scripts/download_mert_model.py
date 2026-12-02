"""Download the immutable, hash-checked MERT snapshot used for our cached audio."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def fetch(url, path, expected, cap):
    """Fetch one model file, verifying size and hash before making it available."""
    import requests
    path = Path(path)
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return
    partial = path.with_suffix(path.suffix+'.partial')
    size = 0
    checksum = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(10, 45)) as response:
        response.raise_for_status()
        with partial.open('wb') as handle:
            for block in response.iter_content(1024*1024):
                size += len(block)
                if size > cap:
                    raise ValueError('Download exceeds cap')
                checksum.update(block)
                handle.write(block)
    if checksum.hexdigest() != expected:
        raise ValueError('Downloaded hash mismatch: '+path.name)
    partial.replace(path)


def download(folder):
    config = json.loads((ROOT/'configs/mert_model.json').read_text())
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in config['model_files_sha256'].items():
        target = folder/name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            continue
        url = ('https://huggingface.co/m-a-p/MERT-v1-95M/resolve/'
               + config['model_revision'] + '/' + name)
        temporary = target.with_name(target.name+'.partial')
        checksum = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=120) as source, temporary.open('wb') as destination:
            while True:
                block = source.read(1024*1024)
                if not block:
                    break
                checksum.update(block)
                destination.write(block)
        if checksum.hexdigest() != digest:
            temporary.unlink()
            raise ValueError('Model hash mismatch: '+name)
        temporary.replace(target)
        print('Verified', name)
    (folder/'hub_metadata.json').write_text(json.dumps({'sha':config['model_revision']})+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'data/external/mert_pilot')
    download(parser.parse_args().output)
