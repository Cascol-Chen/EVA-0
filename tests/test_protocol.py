import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import main
from dataset.imagenet import make_loader


class ProtocolTests(unittest.TestCase):
    def test_noise_is_prefix(self):
        self.assertEqual(len(set(main.domains("15c"))), 15)
        self.assertEqual(main.domains("noise"), main.domains("15c")[:3])
        self.assertEqual(main.domains("noise"), ("gaussian_noise", "shot_noise", "impulse_noise"))

    def test_sample_order_and_tail(self):
        with TemporaryDirectory() as root:
            for i in range(7):
                path = Path(root, str(i))
                path.mkdir()
                Image.new("RGB", (224, 224), (i, i, i)).save(path / "a.png")
            random.seed(2020)
            torch.manual_seed(2020)
            loader = make_loader(root, "vit_base", 3, 0)
            batches = list(loader)
            indices = list(range(7))
            random.Random(2020).shuffle(indices)
            torch.manual_seed(2020)
            order = torch.utils.data.DataLoader(indices, batch_size=3, shuffle=True)
            self.assertEqual([y.tolist() for _, y in batches], [y.tolist() for y in order])
            self.assertEqual(len(batches[-1][0]), 1)

    def test_domain_lifetime(self):
        for setting, expected in [("single", [1, 1, 1]), ("continual", [1, 2, 3])]:
            counts = []

            def build(*_):
                def method(x):
                    method.calls += 1
                    counts.append(method.calls)
                    return x

                method.calls = 0
                return method

            argv = [
                "main.py",
                "--method",
                "tent",
                "--device",
                "cpu",
                "--setting",
                setting,
                "--data-corruption",
                "unused",
                "--corruption",
                "noise",
            ]
            loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(torch.eye(2), torch.arange(2)), batch_size=2
            )
            with (
                patch("sys.argv", argv),
                patch("main.timm.create_model"),
                patch("main.build_method", side_effect=build),
                patch("main.make_loader", return_value=loader),
                patch("builtins.print"),
            ):
                main.main()
            self.assertEqual(counts, expected)
