"""Build the MERT extraction manifest for the held-out test split.

The development cache (train + validation) was extracted on a SageMaker T4. The
test split was never extracted, so the single final evaluation needs these
features. The manifest carries no popularity labels. A small, fixed set of
training tracks is also extracted as a calibration set: their local features
are compared to the T4 cache to bound any device/precision mismatch.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'data/external/mert_pilot'
OUT = ROOT/'data/mert_test'
CALIBRATION_TRACKS = 48


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    tracks = pd.read_csv(ROOT/'data/processed/single_artist_tracks.csv.gz',
                         usecols=['track_id', 'preview_url', 'split'])
    model_files = {p.name: sha(p) for p in sorted(MODEL.iterdir())
                   if p.suffix in ('.py', '.json', '.bin') and p.name != 'hub_metadata.json'}
    revision = json.loads((MODEL/'hub_metadata.json').read_text())['sha']
    split_sha = sha(ROOT/'data/processed/split_manifest.csv')
    OUT.mkdir(parents=True, exist_ok=True)
    test = tracks[tracks.split == 'test'].sort_values('track_id')
    calibration = tracks[tracks.split == 'train'].sample(CALIBRATION_TRACKS, random_state=230).sort_values('track_id')
    # Local re-extraction of train + validation, used when the original T4 cache is unavailable.
    development = tracks[tracks.split != 'test'].sort_values('track_id')
    for name, frame, scope in [
        ('development', development, 'Frozen audio extraction of development inputs; no labels supplied.'),
        ('test', test, 'Frozen audio extraction of held-out test inputs; no labels supplied.'),
        ('calibration', calibration, 'Frozen audio extraction of training tracks for device-consistency checks.')]:
        manifest = {'tracks': frame[['track_id', 'preview_url']].to_dict('records'),
                    'model_revision': revision, 'model_files_sha256': model_files,
                    'split_manifest_sha256': split_sha, 'scope': scope}
        (OUT/f'{name}_manifest.json').write_text(json.dumps(manifest))
        print(name, len(frame))


if __name__ == '__main__':
    main()
