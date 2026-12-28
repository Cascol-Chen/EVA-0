"""EVA-0 with one stored perturbation per sample and two batched forwards."""

# Copyright to FOA Authors ICML 2024
# Modified 2026-12-28 to implement the shared EVA-0 update and stored noise.

import math

import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .common import entropy, source_features


class EVA0(nn.Module):
    """Online adaptation. Construct after moving the backbone to its device."""

    def __init__(self, adapter, lr=0.001, sigma=0.06, align_weight=None):
        super().__init__()
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self.adapter = adapter.eval()
        self.lr = lr
        self.sigma = sigma
        self.align_weight = adapter.align_weight if align_weight is None else align_weight
        self.params = [p for _, p in adapter.named_affine_params()]
        self.register_buffer("anchor", parameters_to_vector(self.params).detach())
        self.source = None
        self.seen = 0
        self.center = None
        self.history = None
        self.outward = self.inward = 0.0

    @torch.no_grad()
    def obtain_origin_stat(self, loader, num_samples=768):
        groups = source_features(loader, self.adapter.features, self.anchor.device, num_samples)
        # ViT uses one concatenated CLS vector. GN weights the four stages equally.
        self.source = []
        self.moments = []
        for x in groups:
            stats = torch.std_mean(x, dim=0) if len(groups) == 1 else (x.std(0), x.mean(0))
            self.source.append(stats)
            self.moments.append((x.mean(0), x.square().mean(0)))

    def _sample(self, weights, batch_size):
        """Replace every 64th direction with an anchor-guided perturbation."""
        dim = weights.numel()
        z = torch.randn(batch_size, dim, device=weights.device, dtype=weights.dtype)
        first = 63 - self.seen % 64
        self.seen += batch_size
        guided = slice(first, batch_size, 64)
        count = len(range(first, batch_size, 64))
        if count:
            direction = self.anchor - weights
            direction = direction / (direction.norm() + 1e-6) * math.sqrt(dim)
            jitter = torch.rand(count, dim, device=weights.device, dtype=weights.dtype) * 2
            z[guided] = direction * jitter
        return z, guided

    def _alignment(self, groups):
        # Estimate the effect of each sample on the first two moments.
        keep = 0.999
        std_loss = mean_loss = 0
        for x, (std, mean), (m, q) in zip(groups, self.source, self.moments):
            sample_m = (1 - keep) * x + keep * m
            sample_q = (1 - keep) * x.square() + keep * q
            sample_std = (sample_q - sample_m.square()).clamp_min(1e-12).sqrt()
            std_loss = std_loss + (sample_std - std).square().mean(1)
            mean_loss = mean_loss + (sample_m - mean).square().mean(1)
        error = std_loss / len(groups) + mean_loss / len(groups)
        return (1 / (1 - keep)) * self.align_weight * error

    def _evaluate(self, images, z, scale, shift):
        features = self.adapter.features(images, z, scale)
        logits = self.adapter.classify(features)
        prediction = logits if shift is None else self.adapter.classify(features, shift)
        moments = [(x.mean(0), x.square().mean(0)) for x in features]
        return logits, prediction, self._alignment(features), moments

    def _loss(self, logits, norm, alignment):
        scaled = logits / logits.norm(dim=1, keepdim=True) * norm
        if self.center is not None:
            scaled = scaled - self.center
        # The reference uses twice the entropy and half the paper's SGD step.
        return alignment + 2 * entropy(scaled)

    def _balance(self, z, guided, delta):
        """Limit outward updates using the recent inward/outward magnitudes."""
        feedback = delta[guided]
        if feedback.numel() == 0:
            return
        self.outward = 0.9 * self.outward + (1 - 0.9) * feedback.clamp_min(0).sum().item()
        self.inward = 0.9 * self.inward + (1 - 0.9) * (-feedback).clamp_min(0).sum().item()
        ratio = min(1.0, self.inward / max(self.outward, 1e-12))
        z[guided].mul_(torch.where(feedback > 0, ratio, 1.0).unsqueeze(1))

    def _update_stats(self, logits, plus, minus):
        keep = self.adapter.stats_momentum
        center = logits.mean(0)
        self.center = center if self.center is None else keep * self.center + (1 - keep) * center
        for i, ((mp, qp), (mn, qn)) in enumerate(zip(plus, minus)):
            m, q = self.moments[i]
            mean, second = (mp + mn) / 2, (qp + qn) / 2
            self.moments[i] = (keep * m + (1 - keep) * mean, keep * q + (1 - keep) * second)
        last = mean[-self.adapter.model.num_features :]
        self.history = last if self.history is None else 0.9 * self.history + 0.1 * last

    @torch.no_grad()
    def forward(self, images):
        if self.source is None:
            raise RuntimeError("Call obtain_origin_stat(source_loader) before adaptation")
        shift = None
        if self.history is not None:
            shift = self.source[-1][1][-self.history.numel() :] - self.history
        weights = parameters_to_vector(self.params)
        z, guided = self._sample(weights, len(images))

        # The two signs share the noise, anchor, and previous online statistics.
        pos, pred_pos, align_pos, stats_pos = self._evaluate(images, z, self.sigma, shift)
        neg, pred_neg, align_neg, stats_neg = self._evaluate(images, z, -self.sigma, shift)
        logits = (pos + neg) / 2
        norm = logits.norm(dim=1, keepdim=True)
        diff = self._loss(pos, norm, align_pos) - self._loss(neg, norm, align_neg)
        delta = diff / (2 * self.sigma)

        self._balance(z, guided, delta)
        # Keep the reference floating-point reduction order for each backbone.
        if len(stats_pos) == 1:
            gradient = delta.matmul(z) / len(images)
        else:
            gradient = (delta[:, None] * z).mean(0)
        weights.add_(gradient, alpha=-self.lr)  # SGD without momentum or decay
        if len(stats_pos) == 1:
            weights.mul_(0.999).add_(self.anchor, alpha=1 - 0.999)
        else:
            weights = 0.999 * weights + (1 - 0.999) * self.anchor
        vector_to_parameters(weights, self.params)
        self._update_stats(logits, stats_pos, stats_neg)
        return (pred_pos + pred_neg) / 2
