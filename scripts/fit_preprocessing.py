"""Fit the final model's feature encoders on training rows, without baseline sweeps."""
import argparse
import json
from pathlib import Path

import joblib

from baseline_utils import MetadataEncoder
from content_utils import ContentEncoder
from encore_data import ROOT, load_frame


def fit_encoders(frame, content_columns):
    training = frame.loc[frame.split.eq('train')]
    if training.empty:
        raise ValueError('No training rows')
    return MetadataEncoder(min_genre_artists=5).fit(training), ContentEncoder(content_columns).fit(training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=ROOT/'runs')
    args = parser.parse_args()
    meta_path = args.output_root/'metadata_baselines_v1/models/metadata_encoder.joblib'
    content_path = args.output_root/'content_baselines_v1/models/content_encoder.joblib'
    if meta_path.exists() or content_path.exists():
        parser.error('Encoders already exist. Reuse them or choose a fresh --output-root.')
    preparation = json.loads((ROOT/'data/processed/preparation_metadata.json').read_text())
    inputs = preparation['model_inputs']
    columns = (['spotify__'+c for c in inputs['spotify_descriptors']]
               + ['audio__'+c for c in inputs['precomputed_audio_columns']]
               + inputs['precomputed_lyric_features'])
    metadata, content = fit_encoders(load_frame(), columns)
    for path, encoder in [(meta_path, metadata), (content_path, content)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(encoder, path)
        print('Saved', path)


if __name__ == '__main__':
    main()
