# ImageNet-C data setup

Use the [ImageNet validation set](https://www.image-net.org/download.php)
and the [ImageNet-C benchmark](https://zenodo.org/records/2235448).
Extract the archives and arrange the validation images by ImageNet class ID.
The two roots below must use the same class folders.

```text
$IMAGENET/
└── val/
    ├── n01440764/
    │   └── ILSVRC2012_val_*.JPEG
    └── ...

$IMAGENET_C/
├── gaussian_noise/
│   ├── 1/
│   ├── ...
│   └── 5/
│       ├── n01440764/
│       │   └── ILSVRC2012_val_*.JPEG
│       └── ...
├── shot_noise/
├── impulse_noise/
└── ...
```

For `--corruption noise --level 5`, only the three level-5 noise folders
are needed on the target side. Each complete domain has 1,000 classes and
50,000 images. See [CORRUPTIONS](imagenet.py) for the 15-domain order.

Tent only needs ImageNet-C. EVA-0 on both backbones and FOA on ResNet50-GN
estimate source statistics from 768 unlabeled images in `$IMAGENET/val`.
They repeat that step at each single-domain reset. Continual runs compute
the statistics once, before the first domain.

ViT FOA uses all 50,000 validation images and keeps their statistics in
memory for the duration of one run. It still resets the prompts, optimizer
and target statistics in single-domain mode. The `--max-batches` option
limits only the target stream, so the full source pass also runs in short
ViT FOA tests.

| Input | Geometry | ViT normalization | ResNet50-GN normalization |
| --- | --- | --- | --- |
| Clean validation | Resize shorter side to 256, center crop to 224 | 0.5 mean and std | 0.5 mean and std |
| ImageNet-C | Center crop to 224 | 0.5 mean and std | ImageNet channel mean and std |

The loader uses the reference Python shuffle followed by the PyTorch
sampler shuffle. The seed is set once per run. Evaluating a later corruption
in isolation changes the sample stream even in single-domain mode.
