"""Offline regression tests. No pretrained weights or image files required."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import timm
from timm.models.vision_transformer import VisionTransformer
import torch
from torch.nn.utils import parameters_to_vector

from main import build_method
from models.prompts import ResNetPrompt, ViTPrompt
from models.resnet_gn import ResNetGNAdapter
from models.vit import ViTAdapter
from tta_library.eva0 import EVA0
from tta_library.foa import FOA
from tta_library.tent import Tent


def tiny_vit():
    return VisionTransformer(
        img_size=16, patch_size=8, embed_dim=24, num_heads=3, depth=12, num_classes=10
    )


def resnet():
    return timm.create_model("resnet50_gn", pretrained=False, num_classes=10)


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2020)

    def test_layers(self):
        vit = ViTAdapter(timm.create_model("vit_base_patch16_224", pretrained=False))
        expected = [f"blocks.{i}.norm{j}" for i in range(2, 10) for j in (1, 2)] + ["norm"]
        self.assertEqual(list(vit.norms), expected)
        self.assertEqual(sum(vit.widths), 26112)
        gn = ResNetGNAdapter(resnet())
        self.assertEqual(len(gn.norms), 53)
        self.assertEqual(sum(gn.widths), 53120)
        self.assertIn("layer4.0.downsample.1", gn.norms)

    @torch.no_grad()
    def test_batched_perturbation_matches_separate_models(self):
        for model, wrap, size in [(tiny_vit(), ViTAdapter, 16), (resnet(), ResNetGNAdapter, 32)]:
            model.eval()
            adapter = wrap(deepcopy(model))
            x = torch.randn(2, 3, size, size)
            z = torch.randn(2, sum(adapter.widths))
            torch.testing.assert_close(adapter.classify(adapter.features(x)), model(x))
            for scale in [0.06, -0.06]:
                batched = adapter.classify(adapter.features(x, z, scale))
                expected = []
                for sample, row in zip(x, z):
                    separate = deepcopy(model)
                    params = dict(separate.named_parameters())
                    for name, p in adapter.named_affine_params():
                        params[name].copy_(p + scale * row[: p.numel()])
                        row = row[p.numel() :]
                    self.assertEqual(row.numel(), 0)
                    expected.append(separate(sample[None]))
                torch.testing.assert_close(batched, torch.cat(expected), atol=2e-5, rtol=2e-5)
            self.assertTrue(all(layer.noise is None for layer in adapter.norms.values()))

    def test_anchor_position_crosses_domain_boundary(self):
        method = EVA0(ViTAdapter(tiny_vit()))
        method.seen = 49984
        for size, expected in [(16, []), (64, [47]), (128, [47, 111])]:
            z, mask = method._sample(method.anchor, size)
            indices = torch.arange(size)[mask]
            self.assertEqual(indices.tolist(), expected)
            self.assertEqual(torch.count_nonzero(z[mask]).item(), 0)

    def test_eva_uses_two_forwards_and_one_noise_tensor(self):
        model = tiny_vit()
        method = EVA0(ViTAdapter(model))
        x = torch.randn(64, 3, 16, 16)
        method.obtain_origin_stat([x], num_samples=len(x))
        calls = []
        norm = model.blocks[2].norm1

        def record(_module, _inputs):
            calls.append((norm.noise.data_ptr(), norm.scale))

        model.patch_embed.register_forward_pre_hook(record)
        initial = method.anchor.clone()
        for n in (64, 64, 16, 64):
            calls.clear()
            output = method(x[:n])
            self.assertEqual([sign for _, sign in calls], [0.06, -0.06])
            self.assertEqual(calls[0][0], calls[1][0])
            self.assertEqual(output.shape, (n, 10))
            self.assertTrue(torch.isfinite(output).all())
            self.assertFalse(output.requires_grad)
        self.assertEqual(method.seen, 208)
        self.assertTrue(torch.equal(method.anchor, initial))
        self.assertFalse(torch.equal(parameters_to_vector(method.params), initial))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_tent_returns_pre_update_logits(self):
        model = tiny_vit()
        method = Tent(model, lr=0.001)
        x = torch.randn(8, 3, 16, 16)
        initial = model.norm.weight.clone()
        with torch.no_grad():
            expected = model(x)
            output = method(x)
        torch.testing.assert_close(output, expected)
        self.assertFalse(torch.equal(initial, model.norm.weight))
        self.assertFalse(model.head.weight.requires_grad)

    def test_tent_selects_all_norm_affines(self):
        for model in [tiny_vit(), resnet()]:
            method = Tent(model, lr=0.001)
            expected = {
                id(p)
                for layer in model.modules()
                if isinstance(layer, (torch.nn.LayerNorm, torch.nn.GroupNorm))
                for p in layer.parameters()
            }
            self.assertEqual({id(p) for p in model.parameters() if p.requires_grad}, expected)
            self.assertEqual({id(p) for p in method.optimizer.param_groups[0]["params"]}, expected)

    def test_foa_search_budget(self):
        for prompt, size, stem in [
            (ViTPrompt(tiny_vit()), 16, "patch_embed"),
            (ResNetPrompt(resnet()), 32, "conv1"),
        ]:
            method = FOA(prompt)
            x = torch.randn(4, 3, size, size)
            method.obtain_origin_stat([x], num_samples=len(x))
            calls = []
            getattr(prompt.model, stem).register_forward_pre_hook(lambda *_: calls.append(1))
            for _ in range(2):
                calls.clear()
                previous = method.best.clone().flatten()
                with patch.object(method.search, "tell", wraps=method.search.tell) as tell:
                    logits = method(x)
                candidates, losses = tell.call_args.args
                self.assertEqual(len(candidates), 28)
                torch.testing.assert_close(torch.as_tensor(candidates[-1]), previous)
                winner = torch.as_tensor(candidates[losses.index(min(losses))]).float()
                torch.testing.assert_close(method.best.flatten(), winner)
                self.assertEqual(len(calls), 28)
                self.assertTrue(torch.isfinite(logits).all())
                self.assertFalse(logits.requires_grad)

    def test_vit_foa_reuses_only_clean_statistics(self):
        args = SimpleNamespace(
            method="foa",
            arch="vit_base",
            device="cpu",
            seed=2020,
            data=Path("."),
            batch_size=4,
            workers=0,
        )
        x = torch.randn(9, 3, 16, 16)
        loader = torch.utils.data.DataLoader(x, batch_size=4)
        base = tiny_vit()
        with patch("main.make_loader", return_value=loader):
            first = build_method(deepcopy(base), args, {})
            expected = torch.std_mean(first.prompt.features(x)[0], dim=0)
            torch.testing.assert_close(first.source[0], expected)
            first(x[:4])
            second = build_method(deepcopy(base), args, {}, first.source)
        self.assertIs(first.source, second.source)
        self.assertIsNone(second.history)
        self.assertIsNot(first.search, second.search)
        torch.testing.assert_close(second.best, second.prompt.initial)
