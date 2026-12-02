"""Gated residual fusion with adversarial follower debiasing (proposal, Section 5).

    y_hat = f_m(m) + g(m) * f_c(h),          g(m) in (0, 1)
    L     = Huber(y_hat, y) + lambda * CE(d(GRL(h)), b)

m is the metadata context plus three availability flags (MERT, low-risk lyrics,
any lyrics), so the metadata branch is availability-matched with the existing
`*_flags` controls. h concatenates a projection of attention-pooled MERT audio
(learned layer weights + window attention, `MertPool`) and a projection of the
frozen semantic lyric vector. The lyric vector is pooled once during extraction
(attention-mask mean over tokens, then length-weighted over chunks), so the
lyric side has no trainable token attention. This departs from the proposal's
AttnPool(SBERT(lyrics)); token-level attention would need a new extraction job.

The correction is multiplied by a "has any content" indicator, so a song with
neither modality gets exactly the metadata prediction. The adversary d sees h
through a gradient-reversal layer and predicts the artist's training-quantile
follower bucket b; the encoder is pushed to make that harder. Adversary accuracy
is only a weak diagnostic of remaining artist information; a freshly trained
probe on frozen h is the stronger test.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mert_models import MertPool

FOLLOWER_BUCKETS = 5
MODALITY_DROPOUT = 0.1


def residual_spec(family):
    """Resolve residual_<metadata|summaries>[_audio]_<full|noadv|nogate>."""
    parts = family.split('_')
    if (len(parts) not in (3, 4) or parts[0] != 'residual'
            or parts[1] not in ('metadata', 'summaries')
            or parts[-1] not in ('full', 'noadv', 'nogate')
            or (len(parts) == 4 and parts[2] != 'audio')):
        raise ValueError('Unknown residual family: ' + family)
    return dict(summaries=parts[1] == 'summaries', use_lyrics=len(parts) == 3,
                gated=parts[-1] != 'nogate', adversarial=parts[-1] != 'noadv')


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, coefficient):
        ctx.coefficient = coefficient
        return values.view_as(values)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.coefficient * grad, None


def grad_reverse(values, coefficient=1.0):
    """Identity forward; multiplies the gradient by -coefficient (Ganin & Lempitsky, 2015)."""
    return _GradientReversal.apply(values, coefficient)


def follower_buckets(standardized_followers, train_mask, buckets=FOLLOWER_BUCKETS):
    """Quantile buckets using training-row edges only.

    Column 0 of x_metadata is the training-standardized log1p follower count.
    Quantiles are affine-equivariant, so these match the quintile edges saved by
    train_metadata_baselines.py (follower_bin_edges.json) on the raw scale.
    """
    values = np.asarray(standardized_followers, dtype=np.float64)
    train_mask = np.asarray(train_mask, dtype=bool)
    if not train_mask.any():
        raise ValueError('Bucket edges need training rows')
    edges = np.unique(np.quantile(values[train_mask], np.arange(1, buckets) / buckets))
    return np.searchsorted(edges, values, side='right').astype(np.int64), edges


class ResidualFusionRegressor(nn.Module):
    def __init__(self, context_dim, use_audio=True, use_lyrics=True, gated=True, adversarial=True,
                 buckets=FOLLOWER_BUCKETS, modality_dropout=MODALITY_DROPOUT, layers=13,
                 audio_dim=768, lyric_dim=384, broad_lyrics=False, hidden=128, learn_pooling=True):
        super().__init__()
        if context_dim <= 0:
            raise ValueError('Residual fusion requires a metadata context')
        if not (use_audio or use_lyrics):
            raise ValueError('Residual fusion requires at least one content branch')
        if not 0 <= modality_dropout < 1:
            raise ValueError('Modality dropout must be in [0, 1)')
        self.context_dim = context_dim; self.use_audio = use_audio; self.use_lyrics = use_lyrics
        self.gated = gated; self.adversarial = adversarial; self.broad_lyrics = broad_lyrics
        self.modality_dropout = modality_dropout; self.buckets = buckets
        meta_dim = context_dim + 3
        self.metadata = nn.Sequential(nn.Linear(meta_dim,128),nn.ReLU(),nn.Dropout(.2),
            nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
        self.pool = MertPool(layers,audio_dim,learn_pooling) if use_audio else None
        self.audio_projection = nn.Sequential(nn.Linear(audio_dim,hidden),nn.ReLU()) if use_audio else None
        self.lyric_projection = nn.Sequential(nn.Linear(lyric_dim,hidden),nn.ReLU()) if use_lyrics else None
        content_dim = hidden * (int(use_audio) + int(use_lyrics))
        self.correction = nn.Sequential(nn.Dropout(.2),nn.Linear(content_dim,64),nn.ReLU(),
            nn.Dropout(.2),nn.Linear(64,1))
        self.gate = nn.Sequential(nn.Linear(meta_dim,32),nn.ReLU(),nn.Linear(32,1)) if gated else None
        self.adversary = nn.Sequential(nn.Linear(content_dim,64),nn.ReLU(),nn.Linear(64,buckets)) if adversarial else None

    def forward(self, audio, window_mask, context, lyrics, lyric_mask, broad_mask,
                return_parts=False, reversal_coefficient=1.0):
        audio_mask = window_mask.bool().any(dim=1)
        low_mask = lyric_mask.bool(); any_mask = broad_mask.bool()
        if self.training and self.modality_dropout > 0:
            # Drop whole modalities per song; flags follow what the model actually sees.
            batch = context.shape[0]
            audio_mask = audio_mask & (torch.rand(batch, device=context.device) >= self.modality_dropout)
            keep_text = torch.rand(batch, device=context.device) >= self.modality_dropout
            low_mask = low_mask & keep_text; any_mask = any_mask & keep_text
        flags = torch.stack([audio_mask,low_mask,any_mask],dim=1).to(context.dtype)
        meta = torch.cat([context,flags],dim=1)
        parts = []; present = torch.zeros_like(audio_mask)
        if self.use_audio:
            pooled = self.pool(audio,window_mask)[0].masked_fill(~audio_mask[:,None],0)
            parts.append(self.audio_projection(pooled).masked_fill(~audio_mask[:,None],0))
            present = present | audio_mask
        if self.use_lyrics:
            text_mask = any_mask if self.broad_lyrics else low_mask
            text = lyrics.masked_fill(~text_mask[:,None],0)
            parts.append(self.lyric_projection(text).masked_fill(~text_mask[:,None],0))
            present = present | text_mask
        content = torch.cat(parts,dim=1)
        base = self.metadata(meta).flatten()
        correction = self.correction(content).flatten() * present.to(base.dtype)
        gate = torch.sigmoid(self.gate(meta)).flatten() if self.gated else torch.ones_like(base)
        prediction = base + gate * correction
        if not return_parts:
            return prediction
        logits = self.adversary(grad_reverse(content,reversal_coefficient)) if self.adversarial else None
        return dict(prediction=prediction,base=base,correction=correction,gate=gate,
                    content=content,present=present,adversary_logits=logits)


def residual_fusion_loss(parts, target, buckets, adversarial_weight=0.1, huber_delta=1.0):
    """Huber regression plus lambda * follower-bucket cross-entropy on songs with content.

    Returns (total, regression, adversarial) with the last two detached for logging.
    Uses a masked mean rather than boolean indexing to stay deterministic on CUDA.
    """
    regression = F.huber_loss(parts['prediction'],target,delta=huber_delta)
    logits = parts['adversary_logits']
    if logits is None or adversarial_weight == 0:
        return regression, regression.detach(), torch.zeros((),device=target.device)
    weight = parts['present'].to(logits.dtype)
    adversarial = (F.cross_entropy(logits,buckets,reduction='none')*weight).sum()/weight.sum().clamp_min(1)
    return regression + adversarial_weight*adversarial, regression.detach(), adversarial.detach()
