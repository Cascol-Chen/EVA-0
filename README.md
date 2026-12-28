<p align="center">
  <img src="docs/readme/wordmark.svg" width="540" alt="EVA-0 · NeurIPS 2026">
</p>
<h3 align="center">Test-Time Model Evolution with Only Two Forward Passes per Sample</h3>

<p align="center">
  Guohao Chen<sup>*</sup> · Shuaicheng Niu<sup>*</sup> · Geng Li · Yunbei Zhang · Shilin Shan · Chunyan Miao · Jianfei Yang<sup>†</sup><br>
  <sub><sup>*</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Corresponding author</sub>
</p>

<p align="center">
  <a href="https://cascol-chen.github.io/EVA-0-project-page/"><img src="docs/readme/project.svg" height="28" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2605.18867"><img src="docs/readme/paper.svg" height="28" alt="Paper on arXiv"></a>
  <a href="https://github.com/Cascol-Chen/EVA-0/actions/workflows/tests.yml"><img src="docs/readme/tests.svg" height="28" alt="Tests on GitHub Actions"></a>
</p>

<p align="center">
  <a href="#paper-results">Paper&nbsp;Results</a> &ensp;
  <a href="#quick-start">Quick&nbsp;start</a> &ensp;
  <a href="#use-eva-0-in-your-own-loop">PyTorch&nbsp;API</a> &ensp;
  <a href="docs/reproduction.md">Reproduction&nbsp;guide</a> &ensp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <picture>
    <source media="(max-width: 760px)" srcset="docs/readme/metrics-mobile.svg">
    <img src="docs/readme/metrics.svg" width="100%" alt="EVA-0 uses 2 forward passes and 0 backward passes per image. It delivers 14× the throughput of FOA with 2 MB more peak memory than frozen inference.">
  </picture>
  <br>
  <sub>ViT-Base on NVIDIA Jetson Orin Nano &nbsp;·&nbsp; <a href="https://arxiv.org/pdf/2605.18867#page=9">Table 5</a></sub>
</p>

**Two forward passes. Zero backward passes.** EVA-0 adapts vision models
at test time using unlabeled images. Each image tests two opposite changes
to the model. The **average** of the predictions gives its class scores.
The **difference** in loss guides the update for the next batch.

[![EVA-0 evaluates opposite perturbations for each image, averages predictions, and uses loss differences to update the model while keeping it close to the pretrained weights.](docs/eva0.webp)](https://cascol-chen.github.io/EVA-0-project-page/#method)

## How much can a model learn in two passes?

EVA-0 explores **64 directions in parallel** with a batch of 64 images.
Three steps turn those probes into a zeroth-order update.

| Step | What happens inside EVA-0 |
| :--- | :--- |
| **01&nbsp;·&nbsp;Probe** | Each image gets its own perturbation to the normalization weights and biases. EVA-0 adds it in one pass and subtracts it in the other. |
| **02&nbsp;·&nbsp;Score** | Larger logits alone can lower entropy. EVA-0 matches logit scales and centers the logits before computing entropy. It also measures how far features drift from clean data. |
| **03&nbsp;·&nbsp;Update** | Every 64th image tests a move toward the pretrained weights. EVA-0 uses this feedback to limit drift and gently pulls the model back after each update. |

[Interactive walkthrough](https://cascol-chen.github.io/EVA-0-project-page/#method)
&ensp;·&ensp; [PyTorch code](tta_library/eva0.py)

## Paper Results

### Edge efficiency

With ViT-Base on **NVIDIA Jetson Orin Nano**, EVA-0 cuts the forward count
from **28 to 2** compared with FOA and improves Top-1 accuracy by **0.4 points**.
At the same two-pass budget as ZOA, it gains **5.4 points**.

<p align="center">
  <picture>
    <source media="(max-width: 760px)" srcset="docs/readme/efficiency-mobile.svg">
    <img src="docs/readme/efficiency.svg" width="100%" alt="EVA-0 reaches 66.7% Top-1 accuracy at 14.08 FPS with 919 MB peak memory, compared with 917 MB for frozen inference. The table below gives all six methods.">
  </picture>
</p>

[Table 5](https://arxiv.org/pdf/2605.18867#page=9) reports throughput and peak
memory. Top-1 is the single-domain mean across all 15 ImageNet-C corruptions
at severity 5.

| Method | BP | FTTA | #FP | #BP | Top‑1 (%)&nbsp;↑ | FPS&nbsp;↑ | Peak&nbsp;memory (MB)&nbsp;↓ |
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

### Continual adaptation

On ResNet50-GN, EVA-0 averages **45.4%** when the model resets at each
shift and **45.6%** when it carries its adapted weights and statistics
across all 15 shifts. [Tables 1 and 2](https://arxiv.org/pdf/2605.18867#page=7)
report mean Top-1 accuracy (%) on ImageNet-C at severity 5.

| Method | ViT-B single | ViT-B continual | ResNet50-GN single | ResNet50-GN continual |
| --- | ---: | ---: | ---: | ---: |
| Tent | 59.6 | 63.1 | 29.0 | 3.5 |
| DeYO | 65.7 | 58.5 | 45.3 | 13.2 |
| ZOA | 61.3 | 61.1 | 37.3 | 36.5 |
| FOA | 66.3 | 66.6 | 35.3 | 16.8 |
| **EVA-0** | **66.7** | **67.0** | **45.4** | **45.6** |

## Quick start

This is the official PyTorch implementation of the
[computation-efficient variant](https://arxiv.org/pdf/2605.18867#page=18).
It supports [ViT-Base](models/vit.py) and [ResNet50-GN](models/resnet_gn.py)
with [EVA-0](tta_library/eva0.py), [Tent](tta_library/tent.py) and [FOA](tta_library/foa.py).

### 1. Install the dependencies

Run these commands from the repository root in a fresh Python 3.9 environment.
The reference runs used PyTorch 2.1.0 with CUDA 11.8.

```bash
python -m pip install torch==2.1.0 torchvision==0.16.0 \
    --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

### 2. Point to the data

Follow the [data layout](dataset/README.md). The first directory contains
`val/`. The second contains the ImageNet-C corruption folders, starting
with `gaussian_noise/5/`.

```bash
export IMAGENET=/path/to/imagenet
export IMAGENET_C=/path/to/imagenet-c
export CUDA_VISIBLE_DEVICES=0
```

### 3. Run EVA-0 on ImageNet-C

```bash
bash scripts/reproduce.sh eva-0 vit_base continual 15c
```

On the first run, timm downloads the pretrained weights. EVA-0 estimates
feature statistics from 768 unlabeled clean images, then adapts across
all 15 corruptions. The script uses FP32, batch size 64, severity 5 and
seed 2020. It writes `outputs/eva-0_vit_base_continual_15c.json` after
each corruption.

<details>
<summary><strong>Try two batches first</strong> · 128 target images</summary>

```bash
python main.py --method eva-0 --arch vit_base --setting single \
    --data "$IMAGENET" --data-corruption "$IMAGENET_C" \
    --corruption gaussian_noise --batch-size 64 --level 5 \
    --max-batches 2 --output outputs/quickstart.json
```

Check that `outputs/quickstart.json` reports 128 images for Gaussian noise.
Use the full stream for comparisons with the paper.

</details>

<details>
<summary><strong>Compare single-domain and continual adaptation</strong> · three noise corruptions</summary>

Follow the same stream from Gaussian noise to shot noise to impulse noise.
The first run resets the model at each shift. The second keeps its updates.

```bash
export OUTPUT_DIR=outputs/noise
bash scripts/reproduce.sh eva-0 vit_base single noise
bash scripts/reproduce.sh eva-0 vit_base continual noise
python scripts/check_noise.py "$OUTPUT_DIR"/eva-0_vit_base_*_noise.json
```

</details>

<details>
<summary><strong>Run Tent, FOA or ResNet50-GN</strong> · full benchmark</summary>

The four arguments select the method, backbone, protocol and corruptions.

```bash
bash scripts/reproduce.sh tent vit_base continual 15c
bash scripts/reproduce.sh foa vit_base continual 15c
bash scripts/reproduce.sh eva-0 resnet50_gn continual 15c
```

</details>

<details>
<summary><strong>Run the CPU tests</strong> · no ImageNet data or model downloads</summary>

The tests use randomly initialized models to check the forward budget,
per-image perturbations, parameter updates and resets between corruptions.

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

</details>

See the [reproduction guide](docs/reproduction.md) for all four EVA-0 runs,
timing, hyperparameters and the exact layers each model adapts.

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
