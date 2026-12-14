from pathlib import Path

import click

from paddy_doctor.checkpoints import resolve_checkpoint
from paddy_doctor.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_SEED,
    DEFAULT_VAL_FRACTION,
    MODEL_NAMES,
    ONNX_ATOL,
    ONNX_INPUT,
    ONNX_OUTPUT,
    ONNX_RTOL,
)
from paddy_doctor.data import PROJECT_ROOT


@click.command(context_settings={"show_default": True})
@click.option("--model", type=click.Choice((*MODEL_NAMES, "both")), default="both")
@click.option("--seed", default=DEFAULT_SEED)
@click.option(
    "--val-fraction",
    type=click.FloatRange(0, 1, min_open=True, max_open=True),
    default=DEFAULT_VAL_FRACTION,
)
@click.option("--batch-size", type=click.IntRange(min=1), default=DEFAULT_BATCH_SIZE)
@click.option("--split-id", default="seed42_val0.2")
@click.option("--artifacts-dir", type=click.Path(path_type=Path), default="artifacts")
@click.option("--checkpoint", type=click.Path(dir_okay=False, path_type=Path))
def main(
    model: str,
    seed: int,
    val_fraction: float,
    batch_size: int,
    split_id: str,
    artifacts_dir: Path,
    checkpoint: Path | None,
) -> None:
    """Compare ONNX and PyTorch on the validation split."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from torch.utils.data import DataLoader

    from paddy_doctor.models import PaddyClassifier
    from paddy_doctor.training_data import PaddyDataModule

    if checkpoint is not None and model == "both":
        raise click.UsageError("--checkpoint requires a single --model")
    model_names = MODEL_NAMES if model == "both" else (model,)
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

        data = PaddyDataModule(
            root=PROJECT_ROOT,
            seed=seed,
            val_fraction=val_fraction,
            num_workers=0,
            split_file=f"splits/{split_id}.csv",
            preprocessing=dict(classifier.hparams.preprocessing),
        )
        data.prepare_data()
        data.setup("fit")

        loader = DataLoader(
            data.val_set,
            batch_size=batch_size,
            shuffle=False,
        )

        if list(classifier.hparams.classes) != data.classes:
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
                [ONNX_OUTPUT],
                {ONNX_INPUT: inputs},
            )[0]

            error = float(np.max(np.abs(pytorch_output - onnx_output)))
            max_error = max(max_error, error)

            if not np.allclose(
                pytorch_output,
                onnx_output,
                rtol=ONNX_RTOL,
                atol=ONNX_ATOL,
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
