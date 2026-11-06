"""Training-only metadata encoding and grouped evaluation for ENCORE."""
import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


class MetadataEncoder:
    """Numeric scaling and a genre vocabulary fitted on training artists only."""
    numeric_columns = ['log1p_followers', 'release_year']

    def __init__(self, min_genre_artists=5):
        self.min_genre_artists = min_genre_artists

    def fit(self, frame):
        if not frame.split.eq('train').all():
            raise ValueError('Encoder fitting requires training rows only')
        # A prolific artist does not count repeatedly toward genre eligibility.
        artists = frame.drop_duplicates('artist_id')
        counts = Counter(g for text in artists.genres_json for g in set(json.loads(text)))
        self.genres_ = sorted(g for g, count in counts.items() if count >= self.min_genre_artists)
        self.genre_index_ = {g: i for i, g in enumerate(self.genres_)}
        numeric = frame[self.numeric_columns].to_numpy(dtype=float)
        numeric[~np.isfinite(numeric)] = np.nan
        self.medians_ = np.array([np.nanmedian(col) if np.isfinite(col).any() else 0.0 for col in numeric.T])
        filled = np.where(np.isnan(numeric), self.medians_, numeric)
        self.means_ = filled.mean(axis=0)
        self.scales_ = filled.std(axis=0)
        self.scales_[self.scales_ == 0] = 1.0
        self.feature_names_ = self.numeric_columns + [x + '_missing' for x in self.numeric_columns] + ['genres_empty', 'genre_rare_or_unseen'] + ['genre:' + g for g in self.genres_]
        return self

    def transform(self, frame):
        numeric = frame[self.numeric_columns].to_numpy(dtype=float)
        missing = ~np.isfinite(numeric)
        filled = np.where(missing, self.medians_, numeric)
        result = np.zeros((len(frame), len(self.feature_names_)), dtype=np.float32)
        result[:, :2] = (filled - self.means_) / self.scales_
        result[:, 2:4] = missing
        for row, text in enumerate(frame.genres_json):
            genres = json.loads(text)
            result[row, 4] = not genres
            for genre in genres:
                index = self.genre_index_.get(genre)
                if index is None:
                    result[row, 5] = 1
                else:
                    result[row, 6 + index] = 1
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite encoded features')
        return result


def bounded_predictions(prediction):
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite prediction')
    return np.clip(prediction, 0, 100)


def metrics(y, prediction, artists):
    y = np.asarray(y, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if y.shape != prediction.shape or len(artists) != len(y):
        raise ValueError('Misaligned prediction, label or artist arrays')
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError('Nonfinite values in evaluation')
    errors = np.abs(y - prediction)
    rho = float(spearmanr(y, prediction).statistic) if np.ptp(y) > 0 and np.ptp(prediction) > 0 else np.nan
    return {
        'mae': float(errors.mean()),
        'rmse': float(np.sqrt(np.mean((y - prediction) ** 2))),
        'spearman': rho,
        'artist_macro_mae': float(pd.Series(errors).groupby(np.asarray(artists)).mean().mean()),
        'n_tracks': len(y), 'n_artists': len(set(artists)),
    }


def paired_artist_bootstrap(y, reference, candidate, artists, repeats=2000, seed=230):
    """Positive delta means candidate improves MAE; keep paired tracks together."""
    table = pd.DataFrame({'artist': artists,
        'reference_error': np.abs(np.asarray(y) - np.asarray(reference)),
        'candidate_error': np.abs(np.asarray(y) - np.asarray(candidate))})
    grouped = table.groupby('artist').agg(reference_sum=('reference_error', 'sum'),
        candidate_sum=('candidate_error', 'sum'), tracks=('reference_error', 'size'))
    differences = (grouped.reference_sum - grouped.candidate_sum).to_numpy()
    counts = grouped.tracks.to_numpy()
    per_artist = differences / counts
    rng = np.random.default_rng(seed)
    track_deltas, macro_deltas = np.empty(repeats), np.empty(repeats)
    for start in range(0, repeats, 100):
        stop = min(start + 100, repeats)
        sampled = rng.integers(0, len(grouped), size=(stop-start, len(grouped)))
        track_deltas[start:stop] = differences[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
        macro_deltas[start:stop] = per_artist[sampled].mean(axis=1)
    return {'delta_mae': float(differences.sum() / counts.sum()),
        'delta_mae_95pct': np.quantile(track_deltas, [0.025, 0.975]).tolist(),
        'delta_artist_macro_mae': float(per_artist.mean()),
        'delta_artist_macro_mae_95pct': np.quantile(macro_deltas, [0.025, 0.975]).tolist(),
        'bootstrap_replicates': repeats, 'seed': seed,
        'interpretation': 'Exploratory validation interval, conditional on fitted/selected models; not adjusted for model selection or training randomness.'}
