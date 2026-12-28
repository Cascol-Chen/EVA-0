<h1 align="center">EVA-0</h1>
<h3 align="center">Test-Time Model Evolution with Only Two Forward Passes per Sample</h3>
<p align="center"><strong>NeurIPS 2026</strong></p>

<p align="center">
  Guohao Chen<sup>*</sup> · Shuaicheng Niu<sup>*</sup> · Geng Li · Yunbei Zhang · Shilin Shan · Chunyan Miao · Jianfei Yang<sup>†</sup><br>
  <sub><sup>*</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Corresponding author</sub>
</p>

<p align="center">
  <a href="https://cascol-chen.github.io/EVA-0-project-page/"><strong>Project Page</strong></a> &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/2605.18867">Paper</a> &nbsp; · &nbsp;
  <a href="#paper-results">Paper Results</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="tta_library/eva0.py">EVA-0 code</a> &nbsp; · &nbsp;
  <a href="docs/reproduction.md">Reproduction guide</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

**Two forward passes. Zero backward passes.** EVA-0 uses the same two
passes to classify each unlabeled image and adapt the model for the next batch.
On a Jetson Orin Nano, EVA-0 with ViT-Base delivers **14× the throughput of FOA**
and uses just **2 MB more peak memory than frozen inference**
([Table 5](https://arxiv.org/pdf/2605.18867#page=9)).

[![EVA-0 evaluates opposite perturbations for each image, averages predictions, and uses loss differences to update the model while keeping it close to the pretrained weights.](docs/eva0.webp)](https://cascol-chen.github.io/EVA-0-project-page/#method)

## How much can a model learn in two passes?

Give EVA-0 a batch of 64 images and it can try **64 directions at once**.
Three ideas make those two passes useful.

1. **One direction per image.** Each image tests a different change to the
   normalization weights. The second pass reverses the change. The average
   of the two predictions gives the class scores, and the difference in
   losses tells the model which way to move.
2. **A shortcut-resistant loss.** A model can lower entropy just by making
   its logits larger. EVA-0 matches the two logit scales and subtracts a
   running mean before computing entropy.
3. **An anchor against drift.** Every 64th image tests a move toward the
   pretrained weights. EVA-0 uses that feedback to limit steps away from
   the anchor and gently pulls the model back after each update.

[Walk through the three steps](https://cascol-chen.github.io/EVA-0-project-page/#method)
or [read the PyTorch update](tta_library/eva0.py).

## Paper Results

### What does adaptation cost on an edge device?

ViT-Base on **NVIDIA Jetson Orin Nano**. Top-1 is the single-domain mean
over all 15 ImageNet-C corruptions at severity 5.
[Table 5](https://arxiv.org/pdf/2605.18867#page=9) reports throughput and peak memory.

| Method | BP | FTTA | #FP | #BP | Top-1 (%) ↑ | FPS ↑ | Peak memory (MB) ↓ |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | ✗ | ✓ | 1 | 0 | 55.5 | 28.96 | 917 |
| Tent | ✓ | ✓ | 1 | 1 | 59.6 | 14.03 | 3,425 |
| DeYO | ✓ | ✓ | 1–2 | 0–1 | 65.7 | 10.05 | 3,186 |
| ZOA | ✗ | ✗ | 2 | 0 | 61.3 | 14.70 | 918 |
| FOA | ✗ | ✗ | 28 | 0 | 66.3 | 1.00 | 924 |
| **EVA-0** | **✗** | ✗ | **2** | **0** | **66.7** | **14.08** | **919** |

**#FP / #BP** count forward and backward passes per image. **BP** marks
methods that use backpropagation. **FTTA** marks methods that need no source
data or statistics. The standard EVA-0 model uses feature statistics from
768 unlabeled clean images.

At the same two-forward budget as ZOA, EVA-0 gains **5.4 percentage points**
in Top-1 accuracy. Compared with FOA, it cuts the forward count from **28 to 2**
while improving accuracy by **0.4 points**.

### What happens when the distribution keeps changing?

Single-domain runs reset the model at each shift. Continual runs carry
the adapted weights and online statistics across all 15 shifts. The scores
below are mean Top-1 accuracy (%) on ImageNet-C at severity 5 from
[Tables 1 and 2](https://arxiv.org/pdf/2605.18867#page=7).

| Method | ViT-B single | ViT-B continual | ResNet50-GN single | ResNet50-GN continual |
| --- | ---: | ---: | ---: | ---: |
| Tent | 59.6 | 63.1 | 29.0 | 3.5 |
| DeYO | 65.7 | 58.5 | 45.3 | 13.2 |
| ZOA | 61.3 | 61.1 | 37.3 | 36.5 |
| FOA | 66.3 | 66.6 | 35.3 | 16.8 |
| **EVA-0** | **66.7** | **67.0** | **45.4** | **45.6** |

## Quick start

This is the official PyTorch implementation of EVA-0. It includes
[ViT-Base](models/vit.py), [ResNet50-GN](models/resnet_gn.py) and two
baselines, [Tent](tta_library/tent.py) and [FOA](tta_library/foa.py).

### 1. Set up the environment

Run these commands from the repository root in a fresh Python 3.9 environment.
The reference runs used PyTorch 2.1.0 with CUDA 11.8.

```bash
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

**No ImageNet data yet?** Run the CPU tests with randomly initialized models.
They check the forward budget, per-image perturbations, parameter updates
and what happens when a new corruption begins.

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

### 2. Try two batches

[Arrange the data](dataset/README.md) so that the two roots contain
`val/` and `gaussian_noise/5/`, respectively. On the first run, timm
downloads the pretrained weights.

```bash
export IMAGENET=/path/to/imagenet
export IMAGENET_C=/path/to/imagenet-c
export CUDA_VISIBLE_DEVICES=0

python main.py --method eva-0 --arch vit_base --setting single \
    --data "$IMAGENET" --data-corruption "$IMAGENET_C" \
    --corruption gaussian_noise --batch-size 64 --level 5 \
    --max-batches 2 --output outputs/quickstart.json
```

Open `outputs/quickstart.json`. The Gaussian result should contain **128 target
images**. This short run checks the setup. Use the full stream below to
compare accuracy with the paper.

### 3. Follow the model across three shifts

First try **single-domain** adaptation. The model starts fresh for each
corruption. Then try **continual** adaptation. The model keeps its updated
weights and running statistics as Gaussian noise gives way to shot noise
and then impulse noise.

```bash
export OUTPUT_DIR=outputs/noise
bash scripts/reproduce.sh eva-0 vit_base single noise
bash scripts/reproduce.sh eva-0 vit_base continual noise
python scripts/check_noise.py "$OUTPUT_DIR"/eva-0_vit_base_*_noise.json
```

The helper takes `method backbone protocol corruptions`. Swap `vit_base`
for `resnet50_gn` to try the CNN, or use `15c` for the full benchmark.
The [reproduction guide](docs/reproduction.md) covers all four EVA-0 runs,
baseline commands, timing and exact hyperparameters.

## Use EVA-0 in your own loop

Start with a pretrained model on its final device. Supply a clean
`source_loader` and a `target_loader` that yields image-label pairs.
Only the images enter the adapter.

```python
import timm
from models.vit import ViTAdapter
from tta_library.eva0 import EVA0

model = timm.create_model(
    "vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=True
).cuda()

adapt = EVA0(ViTAdapter(model))
adapt.obtain_origin_stat(source_loader)

for images, _ in target_loader:
    logits = adapt(images.cuda())  # Predict this batch and adapt for the next.
    predictions = logits.argmax(dim=1)
```

The adapter wraps normalization layers **in place**. Keep the same adapter
for a continuous stream. For an independent stream, start from a fresh
pretrained model. [Porting to another backbone](docs/reproduction.md#another-backbone)
takes you through the four files needed for ViT and the interface for new models.

## Citation

```bibtex
@inproceedings{chen2026eva0,
  title={{EVA-0}: Test-Time Model Evolution with Only Two Forward Passes per Sample},
  author={Chen, Guohao and Niu, Shuaicheng and Li, Geng and Zhang, Yunbei and
          Shan, Shilin and Miao, Chunyan and Yang, Jianfei},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

## Credits and license

EVA-0 builds on our earlier work on [FOA](https://github.com/mr-eggplant/FOA)
and [ZOA](https://arxiv.org/abs/2508.02180). We thank the authors of
[Tent](https://github.com/DequanWang/tent) for their implementation.

The original EVA-0 code is available under the [MIT License](LICENSE).
FOA-derived portions retain the [NTUITIVE non-commercial terms](licenses/FOA.txt).
See [third-party notices](THIRD_PARTY_NOTICES.md) for the scope of each license.
