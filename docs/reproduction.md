# Reproducing EVA-0 on ImageNet-C

Start with the [installation instructions](../README.md#quick-start) and
[data layout](../dataset/README.md). Run the commands from the repository
root with `IMAGENET` and `IMAGENET_C` set. Tent only uses `IMAGENET_C`.
If timm has already cached the weights, set `HF_HUB_OFFLINE=1` for offline runs.

## Reproduce all 12 noise results

```bash
export OUTPUT_DIR=outputs/noise
for arch in vit_base resnet50_gn; do
    for setting in single continual; do
        bash scripts/reproduce.sh eva-0 "$arch" "$setting" noise
    done
done
python scripts/check_noise.py --all "$OUTPUT_DIR"/eva-0_*_noise.json
```

The [checker](../scripts/check_noise.py) recomputes each accuracy from the
correct count and compares it with [Tables 1 and 2](https://arxiv.org/pdf/2605.18867#page=7)
at one decimal place. With `--all` it requires four distinct reports. To check
one run, pass its JSON file without `--all`. Capped runs are rejected.

Each domain contains 781 batches of 64 images and a final batch of 16.
The order is **Gaussian → shot → impulse**. In continual mode, the first
anchor-guided image in the shot domain is image 48, since the counter carries
over the last 16 Gaussian images.

In single-domain mode the model resets for each corruption, but the random
number generators advance throughout the run. Starting directly at
`shot_noise` changes the order of the images and perturbations. Keep the
three domains together when comparing with the table.

## Run the full benchmark

```bash
export OUTPUT_DIR=outputs/15c
bash scripts/reproduce.sh eva-0 vit_base single 15c
bash scripts/reproduce.sh eva-0 resnet50_gn continual 15c
bash scripts/reproduce.sh tent vit_base single 15c
bash scripts/reproduce.sh foa resnet50_gn continual 15c
```

Each command launches a fresh Python process. The four positional arguments
select any combination below.

| Argument | Choices |
| --- | --- |
| Method | `eva-0`, `tent`, `foa` |
| Backbone | `vit_base`, `resnet50_gn` |
| Protocol | `single` resets online state, `continual` keeps it across domains |
| Corruptions | `15c` in [paper order](../dataset/imagenet.py), `noise` for the first three, or a name such as `gaussian_noise` |

The script uses FP32, batch size 64, severity 5, seed 2020 and eight data
workers. For other settings, see `python main.py --help`. Use `--max-batches 6`
with `main.py` to check the first 384 target images of each domain.

The runner writes JSON after each domain under `$OUTPUT_DIR` (default
`outputs/`). Each report contains the checkpoint, settings, ordered domains,
sample counts, correct predictions and Top-1 accuracy. The mean gives each
domain equal weight using unrounded scores.

The helper enables `--profile`. The timer covers target data loading,
adaptation and scoring. Model setup and clean feature extraction happen
before timing starts. Peak GPU memory is the maximum allocated by PyTorch
during that domain, in MiB.

## What changes during adaptation?

| Method | Backbone passes per target batch | Backpropagation | Updated parameters |
| --- | ---: | --- | --- |
| [EVA-0](../tta_library/eva0.py) | 2 | No | Selected normalization weights and biases |
| [Tent](../tta_library/tent.py) | 1 | Yes | All normalization weights and biases |
| [FOA](../tta_library/foa.py) | 28 | No | Prompt tokens or an input convolution |

### EVA-0

This is the [computation-efficient variant](https://arxiv.org/pdf/2605.18867#page=18).
For ViT-Base, one batch produces a perturbation matrix with shape
`[64, 26112]`. Each image owns one row. Each normalization layer reads its
columns from that matrix. Both signs and the update use the same matrix.

![Figure 2 shows prediction stability, the effect of batch size, and gradient alignment for different perturbation strategies.](perturbations.png)

*Why give each image its own direction?* In the right panel of
[Figure 2](https://arxiv.org/pdf/2605.18867#page=4), the per-image
directions (red) align more closely with the backpropagation gradient
than a single direction shared by the batch (blue). The authors used
backpropagation as a reference for this experiment.

| Setting | ViT-Base | ResNet50-GN |
| --- | --- | --- |
| timm checkpoint | `vit_base_patch16_224.augreg2_in21k_ft_in1k` | `resnet50_gn.a1h_in1k` |
| Adapted layers | `norm1` and `norm2` in blocks 2–9, plus final `norm` | All GroupNorm layers, including stem and shortcuts |
| Layers / scalars | 17 / 26,112 | 53 / 53,120 |
| Alignment features | Concatenated CLS features from 12 blocks | Four pooled stage outputs |
| Alignment weight in code | 1,000 | 100 |
| Weight of previous logits center and feature moments | 0.9 | 0 |
| Unlabeled clean images | 768 | 768 |

**Layer selection.** The released adapters preserve the layers used in
the experiments. The table uses zero-based ViT block indices. The ranges
differ from the description in [Appendix D.2](https://arxiv.org/pdf/2605.18867#page=20).

**Loss and step size.** At batch size 64 the implementation uses
`2 × entropy + λ × alignment` with a step size of 0.001. The paper uses
a step size of 0.002 and alignment weights of 500 and 50. These conventions
give the same SGD update scale. Changing just the learning rate doubles it.

**Stability.** The perturbation scale is 0.06. The two losses use a shared
logit scale so a model cannot favor one sign simply by increasing its logit
norm. Every 64th image probes the direction toward the pretrained parameters.
After the update, the weights move 0.1% of the way back to that anchor.

### Baselines

- **Tent** takes one entropy-minimization step with SGD and momentum 0.9.
  Learning rates are 0.001 for ViT and 0.00025 for GN. The predictions
  returned for scoring precede the update.
- **FOA** scores 27 new CMA-ES candidates and the previous winner with
  entropy and feature alignment. The fitness weight is 0.4 on both backbones.
  ViT learns three prompt tokens and computes clean statistics on the full
  50,000-image validation set once per process. GN learns a residual 7×7
  input convolution, uses 768 clean images and retains the original scalar
  broadcast for the source feature shift. A target batch cap leaves the
  clean pass unchanged.

## Another backbone

For a ViT project, keep these four files in their package directories.
The adaptation code itself depends only on PyTorch.

| File | Responsibility |
| --- | --- |
| [tta_library/eva0.py](../tta_library/eva0.py) | Two forwards, loss differences, update and online state |
| [tta_library/common.py](../tta_library/common.py) | Entropy and source feature collection |
| [models/affine.py](../models/affine.py) | Per-image affine weights and the base adapter |
| [models/vit.py](../models/vit.py) | Layer selection and CLS features |

For ResNet50-GN, substitute [models/resnet_gn.py](../models/resnet_gn.py)
and wrap the model with `ResNetGNAdapter`. The clean loader can yield images
or image-label pairs. The [example loop](../README.md#use-eva-0-in-your-own-loop)
assumes the target loader yields image-label pairs.

To support a new architecture, subclass `FeatureAdapter`.

1. Pass the normalization layer paths in a fixed order. This determines the
   column layout of the perturbation matrix. LayerNorm acts on the last
   dimension. GroupNorm expects NCHW feature maps.
2. Implement `extract(images)` to return a tuple of `[batch, channels]`
   matrices. Each matrix gets equal weight in the alignment loss.
3. Set `stats_momentum` and `align_weight`. Override `classify` if the final
   feature or classifier follows a different convention from timm.
4. Check that the wrapped model gives the original logits without
   perturbation. Next, compare a perturbed batch with separate per-image
   evaluations. See [the adapter tests](../tests/test_adaptation.py).
