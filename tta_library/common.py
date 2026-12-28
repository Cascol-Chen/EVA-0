"""Small tensor operations shared by the three adaptation methods."""

import torch


def entropy(logits):
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


@torch.no_grad()
def source_features(loader, extract, device, num_samples=768):
    """Collect unlabeled features in loader order, grouped by feature stage."""
    batches = []
    count = 0
    for batch in loader:
        images = batch if isinstance(batch, torch.Tensor) else batch[0]
        batches.append(extract(images.to(device)))
        count += len(images)
        if count >= num_samples:
            break
    if count < num_samples:
        raise ValueError(f"Need {num_samples} source images, got only {count}")
    return tuple(torch.cat(group)[:num_samples] for group in zip(*batches))
