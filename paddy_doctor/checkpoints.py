"""Resolve a checkpoint produced by the shared training pipeline."""

import json
from pathlib import Path


def resolve_checkpoint(
    root: Path,
    model: str,
    split_id: str,
    artifacts_dir: Path,
    checkpoint: Path | None = None,
) -> Path:
    if checkpoint is not None:
        path = checkpoint.resolve()
    else:
        summary_path = root / artifacts_dir / split_id / model / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(
                f"No completed training run at {summary_path}. "
                "Train this model/split or pass --checkpoint."
            )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        path = Path(summary["best_checkpoint"])
        if not path.is_absolute():
            path = root / path
    if not path.is_file():
        if path.is_relative_to((root / "pretrained_checkpoints").resolve()):
            from dvc.repo import Repo

            with Repo(str(root)) as repo:
                repo.pull(targets=[str(root / "pretrained_checkpoints.dvc")])
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    with path.open("rb") as checkpoint_file:
        header = checkpoint_file.read(50)
    if header.startswith(b"version https://git-lfs.github.com/spec"):
        raise ValueError(f"{path} is a Git LFS pointer, not model weights")
    return path
