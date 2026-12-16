import torch
from torch.utils.data import DataLoader, Subset


def build_dataloader(tokenized_dataset, batch_size: int, shuffle: bool = True):
    return DataLoader(tokenized_dataset, batch_size=batch_size, shuffle=shuffle)


def select_fraction(dataset, fraction: float, seed: int = 42):
    """Deterministically subsample a Hugging Face Dataset or PyTorch Dataset."""
    if fraction <= 0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction >= 1.0:
        return dataset

    n = max(1, int(len(dataset) * fraction))

    # Preserve Hugging Face Dataset API (.map, .column_names, etc.)
    if hasattr(dataset, "shuffle") and hasattr(dataset, "select"):
        return dataset.shuffle(seed=seed).select(range(n))

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:n].tolist()
    return Subset(dataset, indices)
