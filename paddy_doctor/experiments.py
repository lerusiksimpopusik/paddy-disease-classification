"""Train and compare classifiers with Hydra and MLflow."""

import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

import hydra
import lightning
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from hydra.utils import to_absolute_path
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from mlflow import MlflowClient
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from paddy_doctor.constants import CUBLAS_WORKSPACE
from paddy_doctor.data import PROJECT_ROOT
from paddy_doctor.models import PaddyClassifier
from paddy_doctor.training_data import PaddyDataModule

PLOT_DPI = 160
CONFUSION_FIGSIZE = (11, 9)
CLASS_FIGSIZE = (13, 6)
CLASS_BAR_WIDTH = 0.26
MODEL_BAR_WIDTH = 0.38
MIN_COMPARISON_WIDTH = 8
WIDTH_PER_MODEL = 1.4
COMPARISON_HEIGHT = 5
MAX_COMPARISON_RUNS = 500
CONFUSION_LABEL_ANGLE = 45
CLASS_LABEL_ANGLE = 40
MODEL_LABEL_ANGLE = 25


def _git_metadata(root: Path) -> tuple[str, bool]:
    try:
        commit_id = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return commit_id, not status
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False


def _make_plots(
    classes,
    y_true,
    y_pred,
    output: Path,
    experiment_id: str,
    split_id: str,
    split_hash: str,
    current_model: str,
):
    output.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(
        y_true, y_pred, labels=range(len(classes)), normalize="true"
    )
    fig, ax = plt.subplots(figsize=CONFUSION_FIGSIZE)
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set(
        xticks=range(len(classes)),
        yticks=range(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Предсказанный класс",
        ylabel="Истинный класс",
        title="Нормированная матрица ошибок",
    )
    plt.setp(ax.get_xticklabels(), rotation=CONFUSION_LABEL_ANGLE, ha="right")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    confusion_path = output / "confusion_matrix.png"
    fig.savefig(confusion_path, dpi=PLOT_DPI)
    plt.close(fig)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(classes)), zero_division=0
    )
    positions = np.arange(len(classes))
    width = CLASS_BAR_WIDTH
    fig, ax = plt.subplots(figsize=CLASS_FIGSIZE)
    ax.bar(positions - width, precision, width, label="Precision")
    ax.bar(positions, recall, width, label="Recall")
    ax.bar(positions + width, f1, width, label="F1")
    ax.set(
        xticks=positions,
        xticklabels=classes,
        ylim=(0, 1),
        ylabel="Score",
        title="Метрики по классам",
    )
    plt.setp(ax.get_xticklabels(), rotation=CLASS_LABEL_ANGLE, ha="right")
    ax.legend()
    fig.tight_layout()
    class_path = output / "class_metrics.png"
    fig.savefig(class_path, dpi=PLOT_DPI)
    plt.close(fig)

    client = MlflowClient()
    runs = client.search_runs(
        [experiment_id],
        max_results=MAX_COMPARISON_RUNS,
        order_by=["attributes.start_time ASC"],
    )
    points = {}
    for run in runs:
        if (
            run.data.params.get("split_id") != split_id
            or run.data.params.get("split_sha256") != split_hash
        ):
            continue
        model_name = run.data.params.get(
            "model.name", run.data.params.get("model", "model")
        )
        acc = run.data.metrics.get("accuracy")
        macro = run.data.metrics.get("macro_f1")
        if acc is not None and macro is not None:
            points[model_name] = (acc, macro)
    points[current_model] = (
        accuracy_score(y_true, y_pred),
        f1_score(
            y_true, y_pred, labels=range(len(classes)), average="macro", zero_division=0
        ),
    )
    names = list(points)
    positions = np.arange(len(names))
    width = MODEL_BAR_WIDTH
    fig, ax = plt.subplots(
        figsize=(
            max(MIN_COMPARISON_WIDTH, len(names) * WIDTH_PER_MODEL),
            COMPARISON_HEIGHT,
        )
    )
    ax.bar(
        positions - width / 2,
        [points[name][0] for name in names],
        width,
        label="Accuracy",
    )
    ax.bar(
        positions + width / 2,
        [points[name][1] for name in names],
        width,
        label="Macro F1",
    )
    ax.set(
        xticks=positions,
        xticklabels=names,
        ylim=(0, 1),
        ylabel="Score",
        title="Сравнение запусков на общем validation split",
    )
    plt.setp(ax.get_xticklabels(), rotation=MODEL_LABEL_ANGLE, ha="right")
    ax.legend()
    fig.tight_layout()
    comparison_path = output / "model_comparison.png"
    fig.savefig(comparison_path, dpi=PLOT_DPI)
    plt.close(fig)
    return [confusion_path, class_path, comparison_path], precision, recall, f1


class MetricHistory(Callback):
    """Record epoch metrics in the active MLflow run and local plots directory."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.rows = []

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        self._record(trainer, "val_")

    def on_train_epoch_end(self, trainer, pl_module):
        self._record(trainer, "train_")

    def _record(self, trainer, prefix):
        metrics = {
            name: float(value)
            for name, value in trainer.callback_metrics.items()
            if name.startswith(prefix)
        }
        mlflow.log_metrics(metrics, step=trainer.current_epoch)
        epoch = trainer.current_epoch
        if not self.rows or self.rows[-1]["epoch"] != epoch:
            self.rows.append({"epoch": epoch})
        self.rows[-1].update(metrics)
        self.directory.mkdir(parents=True, exist_ok=True)
        columns = sorted({key for row in self.rows for key in row})
        with (self.directory / "history.csv").open("w", newline="") as history_file:
            writer = csv.DictWriter(history_file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.rows)

    def save_loss_plot(self):
        figure, axes = plt.subplots()
        for metric in ("train_loss", "val_loss"):
            values = {row["epoch"]: row[metric] for row in self.rows if metric in row}
            axes.plot(list(values), list(values.values()), label=metric)
        axes.set(xlabel="Epoch", ylabel="Loss")
        axes.legend()
        figure.tight_layout()
        figure.savefig(self.directory / "loss.png", dpi=PLOT_DPI)
        plt.close(figure)
        figure, axes = plt.subplots()
        for metric in ("val_acc", "val_macro_f1"):
            values = {row["epoch"]: row[metric] for row in self.rows if metric in row}
            axes.plot(list(values), list(values.values()), label=metric)
        axes.set(xlabel="Epoch", ylabel="Score", ylim=(0, 1))
        axes.legend()
        figure.tight_layout()
        figure.savefig(self.directory / "validation_metrics.png", dpi=PLOT_DPI)
        plt.close(figure)


@hydra.main(
    version_base=None, config_path=str(PROJECT_ROOT / "configs"), config_name="config"
)
def main(cfg: DictConfig) -> None:
    if cfg.trainer.max_epochs < 1 or cfg.data.batch_size < 1:
        raise ValueError("Epoch count and batch size must be positive")
    if not 0 < cfg.data.val_fraction < 1 or cfg.data.num_workers < 0:
        raise ValueError("Invalid validation fraction or worker count")
    if cfg.model.learning_rate <= 0 or cfg.model.weight_decay < 0:
        raise ValueError("Invalid optimizer parameters")
    plt.switch_backend("Agg")
    root = Path(to_absolute_path(cfg.data.root)).resolve()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
    lightning.seed_everything(cfg.seed, workers=True)
    preprocessing = OmegaConf.to_container(cfg.preprocessing, resolve=True)
    data = PaddyDataModule(
        root=root,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        val_fraction=cfg.data.val_fraction,
        seed=cfg.seed,
        split_file=cfg.split_file,
        preprocessing=preprocessing,
    )
    data.prepare_data()
    data.setup("fit")
    model = PaddyClassifier(
        cfg.model.name,
        data.classes,
        cfg.model.learning_rate,
        cfg.model.weight_decay,
        cfg.model.pretrained,
        initialize_from_weights=cfg.model.pretrained,
        preprocessing=preprocessing,
    )

    model_dir = root / cfg.output_dir / cfg.split_id / cfg.model.name
    run_id = uuid4().hex
    artifact_dir = model_dir / run_id
    plot_dir = root / cfg.plots_dir / run_id
    history = MetricHistory(plot_dir)
    checkpoint = ModelCheckpoint(
        dirpath=artifact_dir / "checkpoints",
        filename="epoch{epoch:02d}-f1{val_macro_f1:.4f}",
        monitor="val_macro_f1",
        mode="max",
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    callbacks = [
        checkpoint,
        history,
        EarlyStopping(monitor="val_macro_f1", mode="max", patience=cfg.patience),
    ]
    accelerator = cfg.trainer.accelerator
    if accelerator == "auto":
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    precision = cfg.trainer.precision if accelerator == "gpu" else "32-true"
    trainer = lightning.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator=accelerator,
        devices=cfg.trainer.devices,
        precision=precision,
        deterministic=cfg.trainer.deterministic,
        limit_train_batches=cfg.trainer.limit_train_batches,
        limit_val_batches=cfg.trainer.limit_val_batches,
        callbacks=callbacks,
        default_root_dir=artifact_dir,
        logger=False,
        enable_progress_bar=True,
    )

    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)
    with mlflow.start_run(run_name=cfg.run_name) as active_run:
        commit_id, git_worktree_clean = _git_metadata(PROJECT_ROOT)
        params = OmegaConf.to_container(cfg, resolve=True)

        def flatten(values, prefix=""):
            flattened = {}
            for key, value in values.items():
                name = f"{prefix}.{key}" if prefix else key
                if isinstance(value, dict):
                    flattened.update(flatten(value, name))
                else:
                    flattened[name] = (
                        json.dumps(value, ensure_ascii=False)
                        if isinstance(value, (list, dict))
                        else str(value)
                    )
            return flattened

        split_path = root / cfg.split_file
        split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
        mlflow.log_params(
            {
                **flatten(params),
                "git_commit_id": commit_id,
                "git_worktree_clean": git_worktree_clean,
                "split_sha256": split_hash,
                "image_size": preprocessing["image_size"],
            }
        )
        plot_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(
            config=OmegaConf.create(
                {
                    "parameters": params,
                    "git_commit_id": commit_id,
                    "git_worktree_clean": git_worktree_clean,
                    "split_sha256": split_hash,
                    "mlflow_run_id": active_run.info.run_id,
                }
            ),
            f=str(plot_dir / "run.yaml"),
        )
        mlflow.log_dict(params, "config.yaml")
        mlflow.log_artifact(str(split_path), artifact_path="data")
        trainer.fit(model, datamodule=data)
        best_path = str(Path(checkpoint.best_model_path).resolve())
        best_model = (
            PaddyClassifier.load_from_checkpoint(best_path) if best_path else model
        )
        best_model.eval()
        device = torch.device("cuda" if accelerator == "gpu" else "cpu")
        best_model.to(device)
        y_true, y_pred = [], []
        with torch.inference_mode():
            for images, labels in data.val_dataloader():
                predictions = best_model(images.to(device)).argmax(dim=1).cpu().numpy()
                y_pred.extend(predictions.tolist())
                y_true.extend(labels.numpy().tolist())
        accuracy = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(
            y_true,
            y_pred,
            labels=range(len(data.classes)),
            average="macro",
            zero_division=0,
        )
        balanced = balanced_accuracy_score(y_true, y_pred)
        mlflow.log_metrics(
            {
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "balanced_accuracy": balanced,
                "best_val_macro_f1": (
                    float(checkpoint.best_model_score.cpu())
                    if checkpoint.best_model_score is not None
                    else macro_f1
                ),
            }
        )
        report = classification_report(
            y_true,
            y_pred,
            labels=range(len(data.classes)),
            target_names=data.classes,
            output_dict=True,
            zero_division=0,
        )
        metrics_dir = artifact_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        report_path = metrics_dir / "classification_report.csv"
        with report_path.open("w", newline="", encoding="utf-8") as report_file:
            writer = csv.writer(report_file)
            writer.writerow(["class", "precision", "recall", "f1-score", "support"])
            for label, scores in report.items():
                if isinstance(scores, dict):
                    writer.writerow(
                        [
                            label,
                            scores.get("precision", ""),
                            scores.get("recall", ""),
                            scores.get("f1-score", ""),
                            scores.get("support", ""),
                        ]
                    )
        mlflow.log_artifact(str(report_path), "metrics")
        history.save_loss_plot()
        mlflow.log_artifacts(str(plot_dir), "history")
        plot_dir = root / cfg.plots_dir / run_id
        paths, precision_scores, recall_scores, f1_scores = _make_plots(
            data.classes,
            y_true,
            y_pred,
            plot_dir,
            active_run.info.experiment_id,
            cfg.split_id,
            split_hash,
            cfg.model.name,
        )
        for index, label in enumerate(data.classes):
            mlflow.log_metric(f"precision_{label}", float(precision_scores[index]))
            mlflow.log_metric(f"recall_{label}", float(recall_scores[index]))
            mlflow.log_metric(f"f1_{label}", float(f1_scores[index]))
        for path in paths:
            mlflow.log_artifact(str(path), "plots")
        if best_path:
            mlflow.log_artifact(best_path, "model")
        summary = {
            "model": cfg.model.name,
            "git_commit_id": commit_id,
            "split_id": cfg.split_id,
            "seed": cfg.seed,
            "val_fraction": cfg.data.val_fraction,
            "split_file": str(split_path.resolve()),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "balanced_accuracy": balanced,
            "best_checkpoint": best_path,
            "mlflow_run_id": active_run.info.run_id,
        }
        summary_path = artifact_dir / "summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (model_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        OmegaConf.save(
            config=OmegaConf.create(summary), f=str(plot_dir / "summary.yaml")
        )
        mlflow.log_artifact(str(plot_dir / "summary.yaml"), "history")
        mlflow.log_artifact(str(summary_path), "metrics")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
