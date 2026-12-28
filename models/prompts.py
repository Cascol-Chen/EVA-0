"""Input prompts for FOA. The pretrained backbone stays frozen.

Copyright to FOA Authors ICML 2024
Modified 2026-12-28 to share feature extraction with EVA-0.
"""

import math

import torch
from torch import nn

from .resnet_gn import resnet_features
from .vit import vit_features


class ViTPrompt(nn.Module):
    def __init__(self, model, num_prompts=3):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        width = model.embed_dim
        patch_area = math.prod(model.patch_embed.patch_size)
        bound = math.sqrt(6 / (3 * patch_area + width))
        initial = torch.empty(1, num_prompts, width).uniform_(-bound, bound)
        self.register_buffer("initial", initial)

    def features(self, images, prompt=None):
        return vit_features(self.model, images, prompt)


class ResNetPrompt(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        # Match the RNG consumed by the original zero-initialized input conv.
        kernel = nn.Conv2d(3, 3, kernel_size=7, padding=3, bias=False)
        self.register_buffer("initial", torch.zeros_like(kernel.weight))

    def features(self, images, prompt=None):
        if prompt is not None:
            images = images + nn.functional.conv2d(images, prompt, padding=3)
        return resnet_features(self.model, images)
