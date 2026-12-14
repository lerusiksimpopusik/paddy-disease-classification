"""Validate image preprocessing settings shared by training and inference."""

from pathlib import Path

import numpy as np


def preprocessing_settings(settings: dict | None = None) -> dict:
    if settings is None:
        from omegaconf import OmegaConf

        config = (
            Path(__file__).resolve().parents[1] / "configs/preprocessing/default.yaml"
        )
        settings = OmegaConf.to_container(OmegaConf.load(config), resolve=True)
    settings = dict(settings)
    for name in ("image_size", "resize_size"):
        if not isinstance(settings[name], int) or settings[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if settings["resize_size"] < settings["image_size"]:
        raise ValueError("resize_size must be >= image_size")
    for name in ("crop_scale", "crop_ratio"):
        values = settings[name]
        if len(values) != 2 or not 0 < values[0] <= values[1]:
            raise ValueError(f"Invalid {name}")
    if settings["crop_scale"][1] > 1:
        raise ValueError("crop_scale must not exceed 1")
    for name in ("horizontal_flip_probability", "vertical_flip_probability"):
        if not 0 <= settings[name] <= 1:
            raise ValueError(f"Invalid {name}")
    for name in ("mean", "std"):
        values = settings[name]
        if len(values) != 3 or not np.isfinite(values).all():
            raise ValueError(f"{name} must contain three finite RGB values")
    if any(value <= 0 for value in settings["std"]):
        raise ValueError("Normalization std must be positive")
    return settings
