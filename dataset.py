import csv
import os
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(image_size: int = 224) -> transforms.Compose:
    """Return the default preprocessing pipeline for IDRiD images."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class IDRiDDataset(Dataset):
    """PyTorch dataset wrapper for the IDRiD retinal fundus dataset."""

    def __init__(
        self,
        image_dir: str,
        labels_csv: str,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.image_dir = image_dir
        self.transform = transform if transform is not None else build_transforms()
        self.samples = self._load_annotations(labels_csv)

    def _load_annotations(self, labels_csv: str) -> List[Tuple[str, int]]:
        annotations: List[Tuple[str, int]] = []
        with open(labels_csv, "r", newline="") as handle:
            reader = csv.DictReader(handle)
            if "image" not in reader.fieldnames or "label" not in reader.fieldnames:
                raise ValueError("CSV file must contain 'image' and 'label' columns.")
            for row in reader:
                img_path = os.path.join(self.image_dir, row["image"])
                if not os.path.isfile(img_path):
                    continue
                annotations.append((img_path, int(row["label"])))
        if not annotations:
            raise RuntimeError("No valid image paths were found in the provided CSV.")
        return annotations

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, label = self.samples[index]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def split_dataset(
    dataset: Dataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Dataset, Dataset, Dataset]:
    """Split the dataset into train/val/test subsets."""
    if not 0.999 <= train_ratio + val_ratio + test_ratio <= 1.001:
        raise ValueError("Train, validation, and test ratios must sum to 1.")
    total_len = len(dataset)
    train_len = int(total_len * train_ratio)
    val_len = int(total_len * val_ratio)
    test_len = total_len - train_len - val_len
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [train_len, val_len, test_len], generator=generator)


def build_dataloaders(
    dataset: Dataset,
    batch_size: int = 16,
    num_workers: int = 2,
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, DataLoader]:
    """Create train/val/test dataloaders."""
    train_set, val_set, test_set = split_dataset(dataset, *split_ratios, seed=seed)
    return {
        "train": DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }

