"""Apply a different affine perturbation to each sample in a normal batch."""

import torch.nn as nn
import torch.nn.functional as F


class SampleAffine(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.noise = None
        self.scale = 0.0

    def forward(self, x):
        if self.noise is None:
            return self.layer(x)

        layer = self.layer
        dw, db = self.noise.chunk(2, dim=1)
        weight = layer.weight + self.scale * dw
        bias = layer.bias + self.scale * db
        if isinstance(layer, nn.LayerNorm):
            # Both the token sequence [B, N, C] and a CLS probe [B, C].
            normalized = F.layer_norm(x, layer.normalized_shape, eps=layer.eps)
            shape = (x.size(0),) + (1,) * (x.ndim - 2) + (x.size(-1),)
        else:
            normalized = F.group_norm(x, layer.num_groups, eps=layer.eps)
            shape = (x.size(0), x.size(1), 1, 1)
        return normalized * weight.view(shape) + bias.view(shape)


class FeatureAdapter(nn.Module):
    """Wrap selected norms once. All other layers run their original forward."""

    def __init__(self, model, names):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.norms = {}
        self.widths = []
        for name in names:
            layer = model.get_submodule(name)
            if (
                not isinstance(layer, (nn.LayerNorm, nn.GroupNorm))
                or layer.weight is None
                or layer.bias is None
            ):
                raise ValueError(f"Expected an affine LayerNorm or GroupNorm at {name}")
            parent, _, attr = name.rpartition(".")
            wrapper = SampleAffine(layer)
            setattr(model.get_submodule(parent), attr, wrapper)
            self.norms[name] = wrapper
            self.widths.append(layer.weight.numel() + layer.bias.numel())

    def named_affine_params(self):
        for name, wrapper in self.norms.items():
            yield name + ".weight", wrapper.layer.weight
            yield name + ".bias", wrapper.layer.bias

    def features(self, images, perturbation=None, scale=0.0):
        if perturbation is None:
            return self.extract(images)
        # Views into the same [batch, parameters] tensor for both signs.
        pieces = perturbation.split(self.widths, dim=1)
        for norm, piece in zip(self.norms.values(), pieces):
            norm.noise, norm.scale = piece, scale
        try:
            return self.extract(images)
        finally:
            for norm in self.norms.values():
                norm.noise = None

    def classify(self, features, shift=None):
        last = features[-1][:, -self.model.num_features :]
        return self.model.get_classifier()(last if shift is None else last + shift)
