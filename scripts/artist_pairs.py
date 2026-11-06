"""Artist-uniform training pairs and exhaustive held-out within-artist evaluation."""
import numpy as np
import torch


class ArtistPairSampler:
    def __init__(self, artists, training_mask):
        artists = np.asarray(artists); training_mask = np.asarray(training_mask)
        if training_mask.dtype != bool or training_mask.shape != artists.shape:
            raise ValueError('Expected explicit training mask')
        self.groups = [np.flatnonzero(training_mask & (artists == artist)) for artist in np.unique(artists[training_mask])]
        self.groups = [indices for indices in self.groups if len(indices)>=2]
        if not self.groups: raise ValueError('No eligible training artists')
        self.lengths = np.asarray([len(g) for g in self.groups])
        self.offsets = np.r_[0,np.cumsum(self.lengths)[:-1]]
        self.flat = np.concatenate(self.groups)

    def sample(self, count, rng):
        chosen = rng.integers(len(self.groups),size=count)
        sizes = self.lengths[chosen]
        a = rng.integers(sizes); b = rng.integers(sizes-1); b += b >= a
        return self.flat[self.offsets[chosen]+a],self.flat[self.offsets[chosen]+b]


def all_artist_pairs(artists):
    artists = np.asarray(artists); left=[]; right=[]
    for artist in np.unique(artists):
        indices = np.flatnonzero(artists == artist)
        a,b = np.triu_indices(len(indices),1)
        left.extend(indices[a]); right.extend(indices[b])
    return np.asarray(left,dtype=np.int64),np.asarray(right,dtype=np.int64)


def paired_loss(left, right, target_left, target_right, objective):
    point = .5*((left-target_left).square().mean()+(right-target_right).square().mean())
    difference = ((left-right)-(target_left-target_right)).square().mean()
    if objective == 'pointwise': return point
    if objective == 'pairwise': return difference
    if objective == 'joint': return point+difference
    raise ValueError('Unknown pair objective')


def pair_metrics(y, prediction, artists, pairs=None, tolerance=1e-4):
    y=np.asarray(y); prediction=np.asarray(prediction); artists=np.asarray(artists)
    left,right = all_artist_pairs(artists) if pairs is None else pairs
    if not len(left): return {'pairs':0,'non_tied_pairs':0,'ranking_accuracy':None,'artist_macro_ranking_accuracy':None,'difference_mae':None,'difference_rmse':None,'tied_targets':0}
    if np.any(artists[left] != artists[right]) or np.any(left == right): raise ValueError('Invalid within-artist pairs')
    delta=y[left]-y[right]; predicted=prediction[left]-prediction[right]
    non_tied=delta != 0
    tied_prediction=np.abs(predicted[non_tied])<=tolerance
    correct=(np.sign(delta[non_tied])==np.sign(predicted[non_tied])).astype(float)
    correct[tied_prediction]=.5
    _,group=np.unique(artists[left][non_tied],return_inverse=True)
    macro = (np.bincount(group,weights=correct)/np.bincount(group)).mean() if len(correct) else None
    return dict(pairs=len(left),non_tied_pairs=int(non_tied.sum()),tied_targets=int((~non_tied).sum()),
        ranking_accuracy=float(correct.mean()) if len(correct) else None,
        artist_macro_ranking_accuracy=float(macro) if macro is not None else None,
        difference_mae=float(np.abs(delta-predicted).mean()),difference_rmse=float(np.sqrt(np.mean((delta-predicted)**2))))
