import argparse

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from paddy_doctor.data import PROJECT_ROOT
from paddy_doctor.models import PaddyClassifier
from paddy_doctor.training_data import PaddyDataModule


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["cnn", "efficientnet_b0", "both"],
        default="both",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    model_names = ["cnn", "efficientnet_b0"] if args.model == "both" else [args.model]

    data = PaddyDataModule(
        root=PROJECT_ROOT,
        seed=args.seed,
        val_fraction=args.val_fraction,
        num_workers=0,
    )
    data.prepare_data()
    data.setup("fit")

    loader = DataLoader(
        data.val_set,
        batch_size=args.batch_size,
        shuffle=False,
    )

    for name in model_names:
        checkpoint_dir = PROJECT_ROOT / "artifacts" / name
        checkpoints = list(checkpoint_dir.rglob("*.ckpt"))
        best = [p for p in checkpoints if p.name != "last.ckpt"]

        if len(best) > 1:
            raise RuntimeError(f"Several checkpoints found for {name}")

        checkpoint = best[0] if best else checkpoints[0]

        model = PaddyClassifier.load_from_checkpoint(
            str(checkpoint),
            map_location="cpu",
        )
        network = model.network.eval()

        if list(model.hparams.classes) != data.classes:
            raise ValueError(f"Class order mismatch: {name}")

        onnx_path = PROJECT_ROOT / "deployment" / "models" / f"{name}.onnx"

        onnx.checker.check_model(onnx.load(str(onnx_path)))

        session = ort.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
        )

        max_error = 0.0
        correct = 0
        total = 0
        different_predictions = 0

        for images, labels in loader:
            inputs = images.numpy()

            with torch.no_grad():
                pytorch_output = network(images).numpy()

            onnx_output = session.run(
                ["logits"],
                {"images": inputs},
            )[0]

            error = float(np.max(np.abs(pytorch_output - onnx_output)))
            max_error = max(max_error, error)

            if not np.allclose(
                pytorch_output,
                onnx_output,
                rtol=1e-3,
                atol=1e-4,
            ):
                raise RuntimeError(f"{name}: outputs differ. Max error: {error:.8f}")

            pytorch_pred = np.argmax(pytorch_output, axis=1)
            onnx_pred = np.argmax(onnx_output, axis=1)

            different_predictions += int(np.sum(pytorch_pred != onnx_pred))
            correct += int(np.sum(onnx_pred == labels.numpy()))
            total += len(labels)

        print(f"\n{name}")
        print(f"Validation images: {total}")
        print(f"ONNX accuracy: {correct / total:.4f}")
        print(f"Maximum absolute error: {max_error:.8f}")
        print(f"Different predicted classes: {different_predictions}")
        print("Validation successful")


if __name__ == "__main__":
    main()
