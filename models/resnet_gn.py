"""ResNet-50-GN uses every GroupNorm, including the stem and shortcuts."""

from torch import nn

from .affine import FeatureAdapter


def resnet_features(model, images):
    x = model.maxpool(model.act1(model.bn1(model.conv1(images))))
    features = []
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        x = stage(x)
        features.append(model.global_pool(x).flatten(1))
    return tuple(features)


class ResNetGNAdapter(FeatureAdapter):
    align_weight = 100.0
    stats_momentum = 0.0

    def __init__(self, model):
        names = [n for n, layer in model.named_modules() if isinstance(layer, nn.GroupNorm)]
        super().__init__(model, names)

    def extract(self, images):
        return resnet_features(self.model, images)
