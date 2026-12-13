import csv

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms

from paddy_doctor.data import PROJECT_ROOT
from paddy_doctor.training_data import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

app = FastAPI(title="Paddy Doctor API")

MODEL_DIR = PROJECT_ROOT / "deployment" / "models"
CLASSES_FILE = PROJECT_ROOT / "train.csv"

with open(CLASSES_FILE, encoding="utf-8") as f:
    CLASSES = sorted({row["label"] for row in csv.DictReader(f)})

preprocess = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)

sessions = {}


def get_session(model_name):
    if model_name not in ("cnn", "efficientnet_b0"):
        raise HTTPException(400, "Unknown model")

    if model_name not in sessions:
        path = MODEL_DIR / f"{model_name}.onnx"

        if not path.exists():
            raise HTTPException(404, f"Model not found: {model_name}")

        sessions[model_name] = ort.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
        )

    return sessions[model_name]


@app.get("/")
def root():
    return {"message": "Paddy Doctor API is running"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model: str = "efficientnet_b0",
):
    try:
        image = Image.open(file.file).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image")

    session = get_session(model)

    inputs = preprocess(image).unsqueeze(0).numpy().astype(np.float32)
    logits = session.run(["logits"], {"images": inputs})[0][0]

    probabilities = np.exp(logits - np.max(logits))
    probabilities /= probabilities.sum()

    prediction = int(np.argmax(probabilities))

    return {
        "model": model,
        "prediction": CLASSES[prediction],
        "confidence": float(probabilities[prediction]),
        "probabilities": {
            name: float(probability)
            for name, probability in zip(CLASSES, probabilities)
        },
    }
