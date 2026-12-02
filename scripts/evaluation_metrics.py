"""Point prediction metrics shared by the final trainer and locked evaluation."""
import numpy as np
from scipy.stats import spearmanr


def score(y, prediction, artists):
    """Use the original experiment's arithmetic and equally weight artist MAEs."""
    error = np.abs(y - prediction)
    _, group = np.unique(artists, return_inverse=True)
    correlation = (float(spearmanr(y, prediction).statistic)
                   if np.ptp(y) > 0 and np.ptp(prediction) > 0 else float('nan'))
    return {
        'mae': float(error.mean()),
        'rmse': float(np.sqrt(np.mean((y - prediction) ** 2))),
        'spearman': correlation,
        'artist_macro_mae': float((np.bincount(group, weights=error) / np.bincount(group)).mean()),
    }
