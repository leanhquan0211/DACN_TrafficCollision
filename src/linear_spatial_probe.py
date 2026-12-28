"""Shared 129-parameter linear point classifier on frozen normalized P3 A/D maps."""
from __future__ import annotations


def make_head(spatial_policy):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    from torch import nn
    if spatial_policy != 'local':
        raise ValueError('Only preregistered full-resolution linear spatial head allowed')
    class LinearSpatialHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Conv2d(128, 1, 1)
        def forward(self, value):
            if value.ndim != 4 or value.shape[1] != 128:
                raise ValueError('Expected batch of canonical128channelA/D maps')
            return self.projection(value).squeeze(1)
    return LinearSpatialHead()
