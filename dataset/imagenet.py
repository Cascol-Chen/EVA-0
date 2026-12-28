"""ImageNet validation statistics and the ordered ImageNet-C stream.

Modified 2026-12-28 from the ImageNet loader used in FOA and EVA.
"""

import random
from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

CORRUPTIONS = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)


def make_loader(root, arch, batch_size, workers, *, source=False):
    operations = [transforms.Resize(256)] if source else []
    if arch == "resnet50_gn" and not source:
        norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    else:
        norm = transforms.Normalize((0.5,) * 3, (0.5,) * 3)
    operations.extend([transforms.CenterCrop(224), transforms.ToTensor(), norm])
    dataset = datasets.ImageFolder(Path(root), transforms.Compose(operations))

    # Both shuffles are part of the reference sample order.
    random.shuffle(dataset.samples)
    dataset.targets = [label for _, label in dataset.samples]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=False,
    )
