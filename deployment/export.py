import argparse

import torch

from paddy_doctor.data import PROJECT_ROOT
from paddy_doctor.models import PaddyClassifier
from paddy_doctor.training_data import IMAGE_SIZE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["cnn", "efficientnet_b0", "both"],
        default="both",
    )
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / "deployment" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_names = ["cnn", "efficientnet_b0"] if args.model == "both" else [args.model]

    for name in model_names:
        checkpoint_dir = PROJECT_ROOT / "artifacts" / name
        checkpoints = list(checkpoint_dir.rglob("*.ckpt"))

        best = [p for p in checkpoints if p.name != "last.ckpt"]

        if len(best) > 1:
            raise RuntimeError(f"Several checkpoints found for {name}: {best}")

        if not best and checkpoints:
            checkpoint = checkpoints[0]
        elif len(best) == 1:
            checkpoint = best[0]
        else:
            raise FileNotFoundError(f"No checkpoint found for {name}")

        model = PaddyClassifier.load_from_checkpoint(
            str(checkpoint),
            map_location="cpu",
        )
        network = model.network.eval()

        dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
        output_path = output_dir / f"{name}.onnx"

        with torch.no_grad():
            torch.onnx.export(
                network,
                dummy_input,
                str(output_path),
                opset_version=17,
                input_names=["images"],
                output_names=["logits"],
                dynamic_axes={
                    "images": {0: "batch_size"},
                    "logits": {0: "batch_size"},
                },
                dynamo=False,
            )

        print(f"Exported: {output_path}")


if __name__ == "__main__":
    main()
