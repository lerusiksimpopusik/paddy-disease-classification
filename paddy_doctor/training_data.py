"""Image loading and persistent stratified validation split."""

import csv
from pathlib import Path

import lightning as L
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from paddy_doctor.data import PROJECT_ROOT, ensure_data

IMAGE_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class PaddyImages(Dataset):
    def __init__(self, root, rows, classes, training=False):
        self.root, self.rows = Path(root), rows
        self.class_to_index = {name: i for i, name in enumerate(classes)}
        ops = (
            [
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
            ]
            if training
            else [transforms.Resize(256), transforms.CenterCrop(IMAGE_SIZE)]
        )
        self.transform = transforms.Compose(
            ops + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / "train_images" / row["label"] / row["image_id"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.class_to_index[row["label"]]


class PaddyDataModule(L.LightningDataModule):
    def __init__(self, root=PROJECT_ROOT, batch_size=32, num_workers=0,
                 val_fraction=0.2, seed=42, split_file="splits/seed42.csv"):
        super().__init__()
        self.root, self.batch_size, self.num_workers = Path(root), batch_size, num_workers
        self.val_fraction, self.seed, self.split_file = val_fraction, seed, Path(split_file)

    def prepare_data(self):
        ensure_data("train", self.root)

    def setup(self, stage=None):
        if hasattr(self, "train_set"):
            return
        with (self.root / "train.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.classes = sorted({row["label"] for row in rows})
        split_path = (
            self.split_file
            if self.split_file.is_absolute()
            else self.root / self.split_file
        )
        if split_path.exists():
            with split_path.open(newline="", encoding="utf-8") as f:
                split_rows = list(csv.DictReader(f))
            if len(split_rows) != len(rows):
                raise ValueError(f"Split {split_path} has duplicate or missing rows")
            if {r["image_id"] for r in split_rows} != {r["image_id"] for r in rows}:
                raise ValueError(f"Split {split_path} does not match train.csv")
            labels_by_id = {r["image_id"]: r["label"] for r in rows}
            if any(labels_by_id[r["image_id"]] != r["label"] for r in split_rows):
                raise ValueError(f"Labels in split {split_path} do not match train.csv")
            train_ids = {r["image_id"] for r in split_rows if r["split"] == "train"}
            val_ids = {r["image_id"] for r in split_rows if r["split"] == "validation"}
            if train_ids | val_ids != {r["image_id"] for r in rows} or train_ids & val_ids:
                raise ValueError(f"Invalid split assignments in {split_path}")
        else:
            train_rows, val_rows = train_test_split(
                rows,
                test_size=self.val_fraction,
                random_state=self.seed,
                stratify=[r["label"] for r in rows],
            )
            train_ids = {r["image_id"] for r in train_rows}
            val_ids = {r["image_id"] for r in val_rows}
            split_path.parent.mkdir(parents=True, exist_ok=True)
            with split_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["image_id", "label", "split"])
                writer.writeheader()
                writer.writerows(
                    {
                        "image_id": row["image_id"],
                        "label": row["label"],
                        "split": (
                            "train" if row["image_id"] in train_ids else "validation"
                        ),
                    }
                    for row in rows
                )
        self.train_set = PaddyImages(
            self.root,
            [row for row in rows if row["image_id"] in train_ids],
            self.classes,
            True,
        )
        self.val_set = PaddyImages(
            self.root,
            [row for row in rows if row["image_id"] in val_ids],
            self.classes,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )
