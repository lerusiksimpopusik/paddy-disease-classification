"""Reproducible image loading for the labeled Paddy Doctor dataset."""

import csv
from pathlib import Path

import lightning as L
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from paddy_doctor.data import PROJECT_ROOT, ensure_data

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PaddyImages(Dataset):
    """Labeled images with an explicit class order shared by both models."""

    def __init__(
        self, root: Path, rows: list[dict], classes: list[str], training: bool
    ):
        self.root = root
        self.rows = rows
        self.class_to_index = {name: index for index, name in enumerate(classes)}
        augment = (
            [
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
            ]
            if training
            else [transforms.Resize(256), transforms.CenterCrop(IMAGE_SIZE)]
        )
        self.transform = transforms.Compose(
            augment
            + [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image_path = self.root / "train_images" / row["label"] / row["image_id"]
        with Image.open(image_path) as image:
            image_tensor = self.transform(image.convert("RGB"))
        return image_tensor, self.class_to_index[row["label"]]


class PaddyDataModule(L.LightningDataModule):
    """Stratified, deterministic split of the competition training set."""

    def __init__(
        self,
        root: Path = PROJECT_ROOT,
        batch_size: int = 32,
        num_workers: int = 0,
        val_fraction: float = 0.2,
        seed: int = 42,
    ):
        super().__init__()
        self.root = Path(root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_fraction = val_fraction
        self.seed = seed
        self.classes: list[str] = []
        self.train_set: PaddyImages | None = None
        self.val_set: PaddyImages | None = None
        self._prepared = False

    def prepare_data(self) -> None:
        if not self._prepared:
            ensure_data("train", self.root)
            self._prepared = True

    def setup(self, stage: str | None = None) -> None:
        if self.train_set is not None:
            return
        with (self.root / "train.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.classes = sorted({row["label"] for row in rows})
        train_rows, val_rows = train_test_split(
            rows,
            test_size=self.val_fraction,
            random_state=self.seed,
            stratify=[row["label"] for row in rows],
        )
        self.train_set = PaddyImages(self.root, train_rows, self.classes, training=True)
        self.val_set = PaddyImages(self.root, val_rows, self.classes, training=False)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )
