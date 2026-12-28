"""Evaluate Tent, FOA or EVA-0 on ImageNet-C.

Modified 2026-12-28 from the FOA and EVA experimental evaluation workflow.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import time

import numpy as np
import timm
import torch

from dataset.imagenet import CORRUPTIONS, make_loader

MODELS = {
    "vit_base": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
    "resnet50_gn": "resnet50_gn.a1h_in1k",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["tent", "foa", "eva-0"], default="eva-0")
    parser.add_argument("--arch", choices=MODELS, default="vit_base")
    parser.add_argument("--setting", choices=["single", "continual"], default="single")
    parser.add_argument("--data", type=Path, help="ImageNet root containing val/")
    parser.add_argument("--data-corruption", type=Path, required=True, help="ImageNet-C root")
    parser.add_argument("--corruption", choices=["15c", "noise", *CORRUPTIONS], default="15c")
    parser.add_argument("--level", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-batches", type=int, help="Limit target batches per domain for debugging"
    )
    parser.add_argument(
        "--profile", action="store_true", help="Report target runtime and CUDA peak"
    )
    parser.add_argument("--output", type=Path, help="Write metrics to a JSON file")
    args = parser.parse_args()
    if args.method != "tent" and args.data is None:
        parser.error("--data is required for EVA-0 and FOA")
    if args.batch_size < 1 or (args.max_batches is not None and args.max_batches < 1):
        parser.error("Batch size and batch limits must be positive")
    if args.method == "foa" and args.batch_size == 1:
        parser.error("FOA requires a batch size of at least 2")
    return args


def domains(corruption):
    if corruption == "15c":
        return CORRUPTIONS
    if corruption == "noise":
        return CORRUPTIONS[:3]
    return (corruption,)


def method_config(method, arch, batch_size):
    vit = arch == "vit_base"
    if method == "tent":
        return dict(lr=0.001 if vit else 0.00025)
    if method == "foa":
        return dict(align_weight=0.4, population=27)
    return dict(lr=0.001 * batch_size / 64, sigma=0.06, align_weight=1000 if vit else 100)


def build_method(model, args, config, foa_source=None):
    model = model.to(args.device).eval().requires_grad_(False)
    if args.method == "tent":
        from tta_library.tent import Tent

        return Tent(model, **config)

    if args.method == "foa":
        from models.prompts import ResNetPrompt, ViTPrompt
        from tta_library.foa import FOA

        prompt = ViTPrompt if args.arch == "vit_base" else ResNetPrompt
        method = FOA(prompt(model).to(args.device), seed=args.seed, **config)
    else:
        from models.resnet_gn import ResNetGNAdapter
        from models.vit import ViTAdapter
        from tta_library.eva0 import EVA0

        adapter = ViTAdapter if args.arch == "vit_base" else ResNetGNAdapter
        method = EVA0(adapter(model), **config)

    # Constructing the source dataset shuffles it even on a FOA cache hit.
    # This preserves the reference ordering of the next target domain.
    loader = make_loader(args.data / "val", args.arch, args.batch_size, args.workers, source=True)
    if foa_source is None:
        method.obtain_origin_stat(loader)
    else:
        method.source = foa_source
    return method


@torch.no_grad()
def evaluate(method, loader, args):
    device = torch.device(args.device)
    cuda_profile = args.profile and device.type == "cuda"
    if cuda_profile:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    total = 0
    correct = torch.zeros((), device=device, dtype=torch.long)
    for step, (images, labels) in enumerate(loader, start=1):
        logits = method(images.to(device, non_blocking=True))
        predicted = logits.topk(1, dim=1).indices[:, 0]
        correct += (predicted == labels.to(device, non_blocking=True)).sum()
        total += len(images)
        if step == 1 or step % 100 == 0:
            print(
                f"  batch {step}/{len(loader)}  top1 {100 * correct.item() / total:.4f}", flush=True
            )
        if step == args.max_batches:
            break
    if args.max_batches is None and total != len(loader.dataset):
        raise RuntimeError("Incomplete evaluation")
    count = correct.item()
    metrics = dict(samples=total, correct=count, top1=100 * count / total)
    if cuda_profile:
        torch.cuda.synchronize(device)
        metrics["peak_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    if args.profile:
        metrics["seconds"] = time.perf_counter() - start
        metrics["images_per_second"] = total / metrics["seconds"]
    return metrics


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    model_name = MODELS[args.arch]
    config = method_config(args.method, args.arch, args.batch_size)
    report = dict(
        args=vars(args),
        model=model_name,
        config=config,
        torch=torch.__version__,
        timm=timm.__version__,
        domains=domains(args.corruption),
        results={},
    )
    print(json.dumps(report, default=str), flush=True)

    # Initialize only once, keeping an unmodified CPU copy for single-domain resets.
    base = timm.create_model(model_name, pretrained=True)
    method = None
    foa_source = None
    for name in report["domains"]:
        print(f"Evaluating {name}", flush=True)
        if method is None:
            method = build_method(deepcopy(base), args, config, foa_source)
            if args.method == "foa" and args.arch == "vit_base":
                # Only immutable clean statistics survive a single-domain reset.
                foa_source = method.source
        root = args.data_corruption / name / str(args.level)
        loader = make_loader(root, args.arch, args.batch_size, args.workers)
        metrics = evaluate(method, loader, args)
        print(name, json.dumps(metrics), flush=True)
        report["results"][name] = metrics
        scores = [row["top1"] for row in report["results"].values()]
        report["mean_top1"] = sum(scores) / len(scores)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
        if args.setting == "single":
            method = None
    print(f"Mean top1 ({len(scores)} domains): {report['mean_top1']:.4f}")


if __name__ == "__main__":
    main()
