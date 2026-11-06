"""Frozen audio/text representations with trainable concatenation or gated fusion."""
import torch
from torch import nn
from mert_models import MertPool


class MultimodalRegressor(nn.Module):
    def __init__(self, context_dim, use_audio=True, use_lyrics=True, gated=False,
                 layers=13, audio_dim=768, lyric_dim=384, broad_lyrics=False):
        super().__init__()
        if gated and (not context_dim or not use_audio or not use_lyrics):
            raise ValueError('Three-branch gating requires metadata, audio and lyrics')
        self.context_dim = context_dim; self.use_audio = use_audio
        self.use_lyrics = use_lyrics; self.gated = gated
        self.broad_lyrics = broad_lyrics
        self.pool = MertPool(layers, audio_dim) if use_audio else None
        dimension = context_dim + 3 + (audio_dim if use_audio else 0) + (lyric_dim if use_lyrics else 0)
        if gated:
            self.projections = nn.ModuleList([
                nn.Sequential(nn.Linear(context_dim,128),nn.ReLU(),nn.Dropout(.2)),
                nn.Sequential(nn.Linear(audio_dim,128),nn.ReLU(),nn.Dropout(.2)),
                nn.Sequential(nn.Linear(lyric_dim,128),nn.ReLU(),nn.Dropout(.2))])
            self.gate = nn.Linear(387,3)
            self.head = nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
        else:
            self.head = nn.Sequential(nn.Linear(dimension,128),nn.ReLU(),nn.Dropout(.2),
                nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))

    def forward(self, audio, window_mask, context, lyrics, lyric_mask, broad_mask, return_gates=False):
        # Mask before projection as biased projections need a second mask below.
        lyric_mask = lyric_mask.bool(); audio_mask = window_mask.any(dim=1)
        flags = torch.stack([audio_mask,lyric_mask,broad_mask.bool()],dim=1).to(context.dtype)
        pooled = self.pool(audio,window_mask)[0] if self.use_audio else None
        branch_mask = broad_mask.bool() if self.broad_lyrics else lyric_mask
        text = lyrics.masked_fill(~branch_mask[:,None],0) if self.use_lyrics else None
        if self.gated:
            present = torch.stack([torch.ones_like(audio_mask),audio_mask,branch_mask],dim=1)
            projected = torch.stack([projection(value) for projection,value in zip(self.projections,[context,pooled,text])],dim=1)
            projected = projected.masked_fill(~present[:,:,None],0)
            logits = self.gate(torch.cat([projected.flatten(1),flags],dim=1))
            weights = logits.masked_fill(~present,torch.finfo(logits.dtype).min).softmax(dim=1)
            result = self.head((projected*weights[:,:,None]).sum(dim=1)).flatten()
            return (result,weights) if return_gates else result
        parts = [context,flags]
        if self.use_audio: parts.append(pooled)
        if self.use_lyrics: parts.append(text)
        return self.head(torch.cat(parts,dim=1)).flatten()
