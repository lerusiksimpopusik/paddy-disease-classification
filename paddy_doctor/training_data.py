"""Reproducible image loading for the labeled Paddy Doctor dataset."""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import lightning
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from paddy_doctor.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    DEFAULT_VAL_FRACTION,
)
from paddy_doctor.data import PROJECT_ROOT, ensure_data
from paddy_doctor.preprocessing import preprocessing_settings


class PaddyImages(Dataset):
    """Labeled images with an explicit class order shared by both models."""

    def __init__(
        self,
        root: Path,
        rows: list[dict],
        classes: list[str],
        training: bool,
        preprocessing: dict | None = None,
    ):
        settings = preprocessing_settings(preprocessing)
        self.root = root
        self.rows = rows
        self.class_to_index = {name: index for index, name in enumerate(classes)}
        augment = (
            [
                transforms.RandomResizedCrop(
                    settings["image_size"],
                    scale=tuple(settings["crop_scale"]),
                    ratio=tuple(settings["crop_ratio"]),
                ),
                transforms.RandomHorizontalFlip(
                    settings["horizontal_flip_probability"]
                ),
                transforms.RandomVerticalFlip(settings["vertical_flip_probability"]),
            ]
            if training
            else [
                transforms.Resize(settings["resize_size"]),
                transforms.CenterCrop(settings["image_size"]),
            ]
        )
        self.transform = transforms.Compose(
            augment
            + [
                transforms.ToTensor(),
                transforms.Normalize(settings["mean"], settings["std"]),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image_path = self.root / "train_images" / row["label"] / row["image_id"]
        with Image.open(image_path) as image:
            image_tensor = self.transform(image.convert("RGB"))
        return image_tensor, self.class_to_index[row["label"]]


class PaddyDataModule(lightning.LightningDataModule):
    """Stratified, deterministic split of the competition training set."""

    def __init__(
        self,
        root: Path = PROJECT_ROOT,
        batch_size: int = DEFAULT_BATCH_SIZE,
        num_workers: int = DEFAULT_NUM_WORKERS,
        val_fraction: float = DEFAULT_VAL_FRACTION,
        seed: int = DEFAULT_SEED,
        split_file: Path | str | None = None,
        preprocessing: dict | None = None,
    ):
        super().__init__()
        self.preprocessing = preprocessing_settings(preprocessing)
        self.root = Path(root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_fraction = val_fraction
        self.seed = seed
        self.split_path = self.root / split_file if split_file is not None else None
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
        train_rows, val_rows = self._split_rows(rows)
        self.train_set = PaddyImages(
            self.root,
            train_rows,
            self.classes,
            training=True,
            preprocessing=self.preprocessing,
        )
        self.val_set = PaddyImages(
            self.root,
            val_rows,
            self.classes,
            training=False,
            preprocessing=self.preprocessing,
        )

    def _split_rows(self, rows: list[dict]) -> tuple[list[dict], list[dict]]:
        split_path = self.split_path
        if split_path is not None and split_path.exists():
            with split_path.open(newline="", encoding="utf-8") as file:
                saved_rows = list(csv.DictReader(file))
            expected = {row["image_id"]: row["label"] for row in rows}
            saved = {row["image_id"]: row["label"] for row in saved_rows}
            if len(saved_rows) != len(expected) or saved != expected:
                raise ValueError(f"Split {split_path} does not match train.csv")
            assignments = {row["image_id"]: row["split"] for row in saved_rows}
            if set(assignments.values()) != {"train", "validation"}:
                raise ValueError(f"Invalid split assignments in {split_path}")
            return (
                [row for row in rows if assignments[row["image_id"]] == "train"],
                [row for row in rows if assignments[row["image_id"]] == "validation"],
            )

        train_rows, val_rows = train_test_split(
            rows,
            test_size=self.val_fraction,
            random_state=self.seed,
            stratify=[row["label"] for row in rows],
        )
        if split_path is not None:
            train_ids = {row["image_id"] for row in train_rows}
            split_path.parent.mkdir(parents=True, exist_ok=True)
            file = NamedTemporaryFile(
                mode="w",
                dir=split_path.parent,
                newline="",
                encoding="utf-8",
                delete=False,
            )
            temporary_path = Path(file.name)
            try:
                with file:
                    writer = csv.DictWriter(
                        file, fieldnames=["image_id", "label", "split"]
                    )
                    writer.writeheader()
                    for row in rows:
                        image_id = row["image_id"]
                        split = "train" if image_id in train_ids else "validation"
                        writer.writerow(
                            {
                                "image_id": image_id,
                                "label": row["label"],
                                "split": split,
                            }
                        )
                temporary_path.replace(split_path)
            finally:
                temporary_path.unlink(missing_ok=True)
            # Keep the same sample order when creating or reusing a split.
            train_rows = [row for row in rows if row["image_id"] in train_ids]
            val_rows = [row for row in rows if row["image_id"] not in train_ids]
        return train_rows, val_rows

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
