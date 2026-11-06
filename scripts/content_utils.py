"""Training-only preprocessing for supplied ENCORE audio/lyric summaries."""
import numpy as np


class ContentEncoder:
    """Fixed signed-log transform, training medians/scales, and bounded z-scores."""
    def __init__(self, columns):
        self.columns = list(columns)

    def _values(self, frame):
        values = frame[self.columns].to_numpy(dtype=np.float64, copy=True)
        values[~np.isfinite(values)] = np.nan
        return np.sign(values) * np.log1p(np.abs(values))

    def fit(self, frame):
        if not frame.split.eq('train').all():
            raise ValueError('Content preprocessing requires training rows only')
        values = self._values(frame)
        self.medians_ = np.array([np.nanmedian(col) if np.isfinite(col).any() else 0. for col in values.T])
        filled = np.where(np.isnan(values), self.medians_, values)
        self.means_ = filled.mean(axis=0)
        self.scales_ = filled.std(axis=0)
        self.scales_[self.scales_ < 1e-12] = 1.
        return self

    def transform(self, frame):
        values = self._values(frame)
        filled = np.where(np.isnan(values), self.medians_, values)
        result = np.clip((filled - self.means_) / self.scales_, -10., 10.).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite encoded content')
        return result


def mask_unavailable(frame, audio_columns, lyric_columns):
    """No arbitrary numeric sentinel may masquerade as observed content."""
    frame = frame.copy()
    frame.loc[~frame.has_audio_features, audio_columns] = np.nan
    frame.loc[~frame.has_lyric_features, lyric_columns] = np.nan
    return frame
