"""Test-time entropy minimization on the affine parameters of LN or GN.

Copyright to Tent Authors ICLR 2021 Spotlight
Modified 2026-12-28 for the EVA-0 evaluation interface.
"""

import torch
from torch import nn

from .common import entropy


class Tent(nn.Module):
    def __init__(self, model, lr):
        super().__init__()
        self.model = model.train().requires_grad_(False)
        params = []
        for layer in model.modules():
            if isinstance(layer, (nn.LayerNorm, nn.GroupNorm)):
                for param in (layer.weight, layer.bias):
                    if param is not None:
                        params.append(param.requires_grad_(True))
        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)

    @torch.enable_grad()
    def forward(self, images):
        logits = self.model(images)
        loss = entropy(logits).mean()
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return logits.detach()
