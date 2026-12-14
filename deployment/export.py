import json
from pathlib import Path

import click

from paddy_doctor.checkpoints import resolve_checkpoint
from paddy_doctor.constants import (
    MODEL_NAMES,
    ONNX_INPUT,
    ONNX_OPSET,
    ONNX_OUTPUT,
    RGB_CHANNELS,
)
from paddy_doctor.data import PROJECT_ROOT


@click.command(context_settings={"show_default": True})
@click.option("--model", type=click.Choice((*MODEL_NAMES, "both")), default="both")
@click.option("--split-id", default="seed42_val0.2")
@click.option("--artifacts-dir", type=click.Path(path_type=Path), default="artifacts")
@click.option("--checkpoint", type=click.Path(dir_okay=False, path_type=Path))
def main(
    model: str, split_id: str, artifacts_dir: Path, checkpoint: Path | None
) -> None:
    """Export trained checkpoints to ONNX."""
    import torch

    from paddy_doctor.models import PaddyClassifier

    if checkpoint is not None and model == "both":
        raise click.UsageError("--checkpoint requires a single --model")
    model_names = MODEL_NAMES if model == "both" else (model,)
    output_dir = PROJECT_ROOT / "deployment" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    for name in model_names:
        checkpoint_path = resolve_checkpoint(
            PROJECT_ROOT, name, split_id, artifacts_dir, checkpoint
        )

        classifier = PaddyClassifier.load_from_checkpoint(
            str(checkpoint_path),
            map_location="cpu",
        )
        if classifier.hparams.model_name != name:
            raise ValueError(f"Checkpoint architecture does not match {name}")
        network = classifier.network.eval()

        image_size = classifier.hparams.preprocessing["image_size"]
        dummy_input = torch.randn(1, RGB_CHANNELS, image_size, image_size)
        output_path = output_dir / f"{name}.onnx"

        with torch.no_grad():
            torch.onnx.export(
                network,
                dummy_input,
                str(output_path),
                opset_version=ONNX_OPSET,
                input_names=[ONNX_INPUT],
                output_names=[ONNX_OUTPUT],
                dynamic_axes={
                    ONNX_INPUT: {0: "batch_size"},
                    ONNX_OUTPUT: {0: "batch_size"},
                },
                dynamo=False,
            )

        metadata = {
            "preprocessing": dict(classifier.hparams.preprocessing),
            "classes": list(classifier.hparams.classes),
        }
        output_path.with_suffix(".json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        print(f"Exported: {output_path}")


if __name__ == "__main__":
    main()
