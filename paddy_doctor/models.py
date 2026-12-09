"""CNN baseline and EfficientNet-B0 classifiers."""

import lightning as L
import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_network(name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    if name == "cnn":
        layers = []
        in_channels = 3
        for out_channels in (32, 64, 128, 256):
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            in_channels = out_channels
        return nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
    if name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Unknown model: {name}")


class PaddyClassifier(L.LightningModule):
    """Shared objective and checkpoint format for both architectures.

    ``pretrained`` records the origin of the run in the checkpoint, while
    ``initialize_from_weights`` downloads ImageNet weights only for a new run.
    This keeps checkpoint loading independent of network access.
    """

    def __init__(
        self,
        model_name: str,
        classes: list[str],
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        pretrained: bool = False,
        initialize_from_weights: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["initialize_from_weights"])
        self.network = build_network(
            model_name, len(classes), pretrained=initialize_from_weights
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        images, labels = batch
        loss = self.loss_fn(self(images), labels)
        self.log(
            "train_loss", loss, on_step=False, on_epoch=True, batch_size=len(labels)
        )
        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        images, labels = batch
        logits = self(images)
        loss = self.loss_fn(logits, labels)
        accuracy = (logits.argmax(dim=1) == labels).float().mean()
        self.log("val_loss", loss, on_step=False, on_epoch=True, batch_size=len(labels))
        self.log(
            "val_acc", accuracy, on_step=False, on_epoch=True, batch_size=len(labels)
        )

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
