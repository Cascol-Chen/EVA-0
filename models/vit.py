"""ViT-B/16 features for the timm AugReg model.

Modified 2026-12-28 to share CLS feature extraction between EVA-0 and FOA.
"""

import torch

from .affine import FeatureAdapter


def vit_features(model, images, prompts=None):
    x = model._pos_embed(model.patch_embed(images))
    if prompts is not None:
        x = torch.cat((x[:, :1], prompts.expand(len(x), -1, -1), x[:, 1:]), dim=1)
    x = model.norm_pre(x)
    probes = []
    for i, block in enumerate(model.blocks):
        x = block(x)
        # Probe with the same perturbed norm used by the next block.
        norm = model.blocks[i + 1].norm1 if i + 1 < len(model.blocks) else model.norm
        probes.append(norm(x[:, 0]))
    return (torch.cat(probes, dim=1),)


class ViTAdapter(FeatureAdapter):
    align_weight = 1000.0
    stats_momentum = 0.9

    def __init__(self, model, blocks=range(2, 10)):
        # Zero-based blocks 2 through 9 and the final norm, in checkpoint order.
        names = [f"blocks.{i}.norm{j}" for i in blocks for j in (1, 2)]
        super().__init__(model, names + ["norm"])

    def extract(self, images):
        return vit_features(self.model, images)
