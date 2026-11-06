"""Trainable heads for cached MERT layer/segment means; not yet fitted models."""
import torch
from torch import nn


class MertPool(nn.Module):
    """Learned layer weighting and content-dependent attention across windows.

    Inputs: (batch, windows, layers, dimension), normalized using training-only
    statistics by the trainer. This pooling is invariant to window order; it
    selects informative windows without modelling their sequence position.
    """
    def __init__(self, layers=13, dimension=768, learn_pooling=True):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(layers), requires_grad=learn_pooling)
        self.learn_pooling = learn_pooling
        self.attention = nn.Sequential(nn.Linear(dimension,128), nn.Tanh(), nn.Linear(128,1)) if learn_pooling else None

    def forward(self, values, window_mask):
        if values.ndim != 4 or window_mask.shape != values.shape[:2]:
            raise ValueError('Expected BxTxLxD values and BxT availability mask')
        mask = window_mask.bool()
        # Missing segments must not affect gradients or predictions, even if their
        # on-disk padding is arbitrary. Normalization must not introduce NaNs.
        values = values.masked_fill(~mask[:,:,None,None],0)
        weights = self.layer_logits.softmax(dim=0)
        pooled_layers = torch.einsum('btld,l->btd', values, weights)
        scores = self.attention(pooled_layers).squeeze(-1) if self.attention is not None else torch.zeros_like(mask,dtype=values.dtype)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        window_weights = scores.softmax(dim=1)*mask.to(values.dtype)
        window_weights = window_weights/window_weights.sum(dim=1,keepdim=True).clamp_min(1e-12)
        pooled = (pooled_layers*window_weights[:,:,None]).sum(dim=1)
        return pooled, window_weights


class MertRegressor(nn.Module):
    """Frozen features -> trainable pooling -> optional metadata -> MLP score."""
    def __init__(self, metadata_dim=0, layers=13, dimension=768, learn_pooling=True):
        super().__init__()
        self.pool = MertPool(layers,dimension,learn_pooling)
        self.metadata_dim = metadata_dim
        self.head = nn.Sequential(nn.Linear(dimension+metadata_dim+1,128),nn.ReLU(),
            nn.Dropout(.2),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))

    def forward(self, audio, window_mask, metadata=None):
        pooled, _ = self.pool(audio,window_mask)
        available = window_mask.any(dim=1).to(audio.dtype).unsqueeze(1)
        parts = [pooled,available]
        if self.metadata_dim:
            if metadata is None or metadata.shape != (len(audio),self.metadata_dim):
                raise ValueError('Missing or invalid metadata input')
            parts.append(metadata)
        return self.head(torch.cat(parts,dim=1)).squeeze(-1)
