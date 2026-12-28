# Attribution and licenses

The [MIT License](LICENSE) covers original EVA-0 contributions.
The notices below apply to the respective upstream portions. The project
license does not replace those terms.

## FOA

Our earlier work [FOA](https://github.com/mr-eggplant/FOA) introduced
forward-only prompt adaptation and activation shifting. The
[NTUITIVE license](licenses/FOA.txt) applies to FOA-derived portions.
It includes non-commercial use and redistribution conditions.

The following files contain adaptations of the FOA implementation or its
evaluation workflow. The files identify the changes made on 2026-12-28.

- [tta_library/foa.py](tta_library/foa.py) and [models/prompts.py](models/prompts.py)
  implement prompt search and activation shifting for both backbones.
- [models/vit.py](models/vit.py) and [tta_library/eva0.py](tta_library/eva0.py)
  build on the CLS feature extraction and feature alignment used by FOA.
- [main.py](main.py) and [dataset/imagenet.py](dataset/imagenet.py)
  adapt the evaluation workflow and data loading.

## Tent

The [Tent baseline](tta_library/tent.py) adapts the
[original implementation](https://github.com/DequanWang/tent) by Dequan Wang
and Evan Shelhamer. Their [MIT license](licenses/Tent.txt) is included.

## ZOA

The experimental implementation builds on
[ZOA](https://arxiv.org/abs/2508.02180). Its [MIT notice](licenses/ZOA.txt)
is preserved for inherited code.

## Paper figure, models and data

The [method overview](docs/eva0.webp) comes from the
[EVA-0 project page](https://cascol-chen.github.io/EVA-0-project-page/#method).
The [perturbation comparison](docs/perturbations.png) reproduces Figure 2
from the [EVA-0 paper](https://arxiv.org/pdf/2605.18867#page=4).

PyTorch, torchvision, timm and pycma are installed separately. The repository
contains no pretrained weights or datasets. Their respective terms apply.
