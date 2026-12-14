"""ONNX inference API with DVC preparation during application startup."""

import csv
import json
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from paddy_doctor.constants import (
    EFFICIENTNET,
    MODEL_NAMES,
    ONNX_INPUT,
    ONNX_OUTPUT,
)
from paddy_doctor.data import CLASS_COUNT, PROJECT_ROOT, ensure_data
from paddy_doctor.preprocessing import preprocessing_settings

PIXEL_MAX = 255.0


def preprocess_image(image: Image.Image, settings: dict) -> np.ndarray:
    """Match torchvision Resize, CenterCrop, ToTensor and Normalize on RGB PIL."""
    resize_size = settings["resize_size"]
    image_size = settings["image_size"]
    width, height = image.size
    if width <= height:
        resized = (resize_size, int(resize_size * height / width))
    else:
        resized = (int(resize_size * width / height), resize_size)
    image = image.resize(resized, resample=Image.Resampling.BILINEAR)
    left = round((image.width - image_size) / 2)
    top = round((image.height - image_size) / 2)
    image = image.crop((left, top, left + image_size, top + image_size))
    pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / PIXEL_MAX
    mean = np.asarray(settings["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(settings["std"], dtype=np.float32)[:, None, None]
    return np.expand_dims((pixels - mean) / std, axis=0)


def get_session(request: Request, model_name: str):
    if model_name not in MODEL_NAMES:
        raise HTTPException(400, "Unknown model")
    sessions = request.app.state.sessions
    if model_name not in sessions:
        path = request.app.state.model_dir / f"{model_name}.onnx"
        if not path.is_file():
            raise HTTPException(404, f"Model not found: {model_name}")
        metadata_path = path.with_suffix(".json")
        if not metadata_path.is_file():
            raise HTTPException(
                503, "Model metadata missing; export the checkpoint again"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        settings = preprocessing_settings(metadata["preprocessing"])
        classes = metadata["classes"]
        if classes != request.app.state.classes:
            raise RuntimeError("Exported class order differs from the dataset")
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        output_shape = session.get_outputs()[0].shape
        if output_shape[-1] != len(classes):
            raise RuntimeError("ONNX output size does not match the class list")
        sessions[model_name] = (session, settings)
    return sessions[model_name]


def create_app(root: Path = PROJECT_ROOT) -> FastAPI:
    """Build the API. Data access occurs only in the lifespan startup."""
    root = Path(root).resolve()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ensure_data("infer", root)
        with (root / "train.csv").open(newline="", encoding="utf-8") as classes_file:
            classes = sorted({row["label"] for row in csv.DictReader(classes_file)})
        if len(classes) != CLASS_COUNT:
            raise ValueError(f"Expected {CLASS_COUNT} inference classes")
        app.state.classes = classes
        app.state.model_dir = root / "deployment" / "models"
        app.state.sessions = {}
        try:
            yield
        finally:
            app.state.sessions.clear()

    app = FastAPI(title="Paddy Doctor API", lifespan=lifespan)

    @app.get("/")
    def health():
        return {"message": "Paddy Doctor API is running"}

    @app.post("/predict")
    def predict(
        request: Request,
        file: UploadFile = File(...),
        model: str = EFFICIENTNET,
    ):
        session, settings = get_session(request, model)
        try:
            with Image.open(file.file) as image:
                inputs = preprocess_image(image.convert("RGB"), settings)
        except (UnidentifiedImageError, OSError, ValueError):
            raise HTTPException(400, "Invalid image")
        logits = session.run([ONNX_OUTPUT], {ONNX_INPUT: inputs})[0][0]
        probabilities = np.exp(logits - np.max(logits))
        probabilities /= probabilities.sum()
        prediction = int(np.argmax(probabilities))
        classes = request.app.state.classes
        return {
            "model": model,
            "prediction": classes[prediction],
            "confidence": float(probabilities[prediction]),
            "probabilities": {
                name: float(probability)
                for name, probability in zip(classes, probabilities)
            },
        }

    return app
