"""HitMusicNet-style baseline (Martín-Gutiérrez et al., IEEE Access 2020).

The original concatenates hand-crafted audio, lyric and metadata features,
compresses them with an autoencoder trained for reconstruction, and feeds the
bottleneck code to an MLP regressor. We keep that two-stage structure with our
leakage-free inputs: the training-standardized metadata plus the supplied
207 audio statistics, Spotify descriptors, six lyric statistics and
availability flags (`x_summaries`). Spotify artist popularity is never used.
Layer widths are ours, chosen to match our other heads' capacity; the paper's
exact sizes are not reproduced.
"""
import torch
from torch import nn


class HitMusicNet(nn.Module):
    def __init__(self, input_dim, hidden=256, code=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, code), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(code, hidden), nn.ReLU(), nn.Linear(hidden, input_dim))
        self.head = nn.Sequential(nn.Linear(code, 128), nn.ReLU(), nn.Dropout(.2),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))

    def reconstruct(self, x):
        return self.decoder(self.encoder(x))

    def forward(self, x):
        return self.head(self.encoder(x)).flatten()

    def freeze_encoder(self):
        self.encoder.requires_grad_(False)


def pretrain_autoencoder(model, x, train_rows, epochs=30, batch=512, seed=230, device='cpu'):
    """Stage 1: unsupervised reconstruction on training rows only (no labels)."""
    generator = torch.Generator().manual_seed(seed)
    params = list(model.encoder.parameters())+list(model.decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    history = []
    for _ in range(epochs):
        model.train(); total = 0.
        order = train_rows[torch.randperm(len(train_rows), generator=generator)]
        for rows in order.split(batch):
            values = x[rows.to(x.device)].to(device)
            loss = nn.functional.mse_loss(model.reconstruct(values), values)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            total += loss.item()*len(rows)
        history.append(total/len(train_rows))
    model.freeze_encoder()
    return history
