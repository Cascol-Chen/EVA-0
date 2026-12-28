"""Forward-only prompt search with activation shifting.

Copyright to FOA Authors ICML 2024
Modified 2026-12-28 to share the CMA-ES loop across ViT and ResNet-GN.
"""

import cma
import torch
from torch import nn

from models.prompts import ViTPrompt
from .common import entropy, source_features


class FOA(nn.Module):
    def __init__(self, prompt, align_weight=0.4, population=27, seed=2020):
        super().__init__()
        self.prompt = prompt.eval()
        self.vit = isinstance(prompt, ViTPrompt)
        self.align_weight = align_weight
        self.best = prompt.initial.clone()
        self.history = None
        self.source = None
        options = dict(seed=seed, popsize=population, maxiter=-1, verbose=-1)
        self.search = cma.CMAEvolutionStrategy([0.0] * self.best.numel(), 1.0, options)
        if not self.vit:
            self.search.adapt_sigma.initialize(self.search)
            self.search.sigma = 0.001

    def _stats(self, groups):
        if self.vit:
            return [torch.std_mean(groups[0], dim=0)]
        return [(x.std(0), x.mean(0)) for x in groups]

    @torch.no_grad()
    def obtain_origin_stat(self, loader, num_samples=None):
        # The original ViT baseline uses the full clean validation set.
        if num_samples is None:
            num_samples = len(loader.dataset) if self.vit else 768
        groups = source_features(loader, self.prompt.features, self.best.device, num_samples)
        self.source = self._stats(groups)

    def _fitness(self, logits, stats):
        if self.vit:
            std, mean = stats[0]
            src_std, src_mean = self.source[0]
            gap = (std - src_std).square().sum() + (mean - src_mean).square().sum()
            return entropy(logits).sum() + self.align_weight * gap * len(logits) / 64

        std_gap = mean_gap = 0
        for (std, mean), (src_std, src_mean) in zip(stats, self.source):
            std_gap += (std - src_std).square().mean()
            mean_gap += (mean - src_mean).square().mean()
        gap = std_gap / len(stats) + mean_gap / len(stats)
        return entropy(logits).mean() + self.align_weight * gap

    @torch.no_grad()
    def forward(self, images):
        if self.source is None:
            raise RuntimeError("Call obtain_origin_stat(source_loader) before adaptation")
        if len(images) < 2:
            raise ValueError("FOA needs at least two images for the sample standard deviation")
        width = self.prompt.model.num_features
        head = self.prompt.model.get_classifier()
        shift = None
        if self.history is not None:
            # The GN reference broadcasts the last scalar of the source mean.
            source_mean = self.source[-1][1]
            target = source_mean[-width:] if self.vit else source_mean[-1]
            shift = target - self.history

        # Score 27 new solutions and the previous winner on this batch.
        candidates = self.search.ask() + [self.best.flatten().cpu().numpy()]
        losses, means = [], []
        best_loss = float("inf")
        result = None
        for candidate in candidates:
            prompt = torch.as_tensor(candidate, device=images.device, dtype=images.dtype)
            prompt = prompt.reshape_as(self.best)
            features = self.prompt.features(images, prompt)
            stats = self._stats(features)
            means.append(stats[-1][1][-width:])
            last = features[-1][:, -width:]
            logits = head(last)
            loss = self._fitness(logits, stats).item()
            losses.append(loss)
            if loss < best_loss:
                self.best, best_loss = prompt, loss
                result = logits if shift is None else head(last + shift)

        if result is None:
            raise FloatingPointError("No FOA candidate had a finite fitness")
        self.search.tell(candidates, losses)
        mean = torch.stack(means).mean(0)
        self.history = mean if self.history is None else 0.9 * self.history + 0.1 * mean
        return result
