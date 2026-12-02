"""Prespecified depth/regularization study using the original frozen MERT cache."""
import torch
from torch import nn
from mert_models import MertPool


def experiment_grid():
    specs=[]
    def add(name,hidden,dropout=.2,weight_decay=.001,kind='mlp'):
        specs.append(dict(name=name,kind=kind,hidden=hidden,dropout=dropout,
                          weight_decay=weight_decay,learning_rate=.0003))
    add('shallow_base',[128,64])
    add('shallow_dropout40',[128,64],dropout=.4)
    add('shallow_decay01',[128,64],weight_decay=.01)
    add('shallow_both',[128,64],dropout=.4,weight_decay=.01)
    add('shallow_small',[64,32])
    add('shallow_wide',[256,128])
    add('shallow_wide_regularized',[256,128],dropout=.4,weight_decay=.01)
    add('deep_near_matched',[128,128,64])
    add('deep_near_matched_regularized',[128,128,64],dropout=.4,weight_decay=.01)
    add('deep_wide',[256,128,64])
    add('deep_wide_regularized',[256,128,64],dropout=.4,weight_decay=.01)
    add('residual128',[128,128],kind='residual')
    add('residual128_regularized',[128,128],dropout=.4,weight_decay=.01,kind='residual')
    return specs


class ResidualBlock(nn.Module):
    """Pre-layer-normalized residual branch, zero-initialized final projection."""
    def __init__(self,width,dropout):
        super().__init__()
        self.branch=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.ReLU(),
                                  nn.Dropout(dropout),nn.Linear(width,width),nn.Dropout(dropout))
        nn.init.zeros_(self.branch[4].weight);nn.init.zeros_(self.branch[4].bias)

    def forward(self,x):return x+self.branch(x)


class RegularizedMertRegressor(nn.Module):
    def __init__(self,context_dim,spec,layers=13,dimension=768):
        super().__init__()
        # Pool construction and baseline head order deliberately match the original.
        self.pool=MertPool(layers=layers,dimension=dimension)
        self.context_dim=context_dim
        size=context_dim+dimension+1
        if spec['kind']=='mlp':
            modules=[]
            for width in spec['hidden']:
                modules.extend([nn.Linear(size,width),nn.ReLU(),nn.Dropout(spec['dropout'])])
                size=width
            modules.append(nn.Linear(size,1));self.head=nn.Sequential(*modules)
        elif spec['kind']=='residual':
            width=spec['hidden'][0]
            # One stem plus two two-layer residual blocks = five hidden linear layers.
            self.head=nn.Sequential(nn.Linear(size,width),nn.ReLU(),nn.Dropout(spec['dropout']),
                ResidualBlock(width,spec['dropout']),ResidualBlock(width,spec['dropout']),nn.Linear(width,1))
        else:raise ValueError('Unknown head architecture')

    def forward(self,audio,window_mask,context):
        if context.shape!=(len(audio),self.context_dim):raise ValueError('Invalid context shape')
        pooled,_=self.pool(audio,window_mask)
        flag=window_mask.any(dim=1).to(audio.dtype).unsqueeze(1)
        return self.head(torch.cat([pooled,flag,context],dim=1)).squeeze(-1)
