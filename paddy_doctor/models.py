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
            layers.extend([
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            ])
            in_channels = out_channels
        return nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
    if name == "efficientnet_b0":
        model = efficientnet_b0(
            weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Unknown model: {name}")


class PaddyClassifier(L.LightningModule):
    def __init__(
        self,
        model_name,
        classes,
        learning_rate=1e-3,
        weight_decay=1e-4,
        pretrained=False,
        initialize_from_weights=False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["initialize_from_weights"])
        self.network = build_network(model_name, len(classes), initialize_from_weights)
        self.loss_fn = nn.CrossEntropyLoss()
        self._val_predictions, self._val_targets = [], []

    def forward(self, images):
        return self.network(images)

    def training_step(self, batch, batch_idx):
        images, labels = batch
        loss = self.loss_fn(self(images), labels)
        self.log(
            "train_loss", loss, on_step=False, on_epoch=True, batch_size=len(labels)
        )
        return loss

    def on_validation_epoch_start(self):
        self._val_predictions, self._val_targets = [], []

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        logits = self(images)
        loss = self.loss_fn(logits, labels)
        predictions = logits.argmax(dim=1)
        self._val_predictions.append(predictions.detach())
        self._val_targets.append(labels.detach())
        self.log("val_loss", loss, on_step=False, on_epoch=True, batch_size=len(labels))

    def on_validation_epoch_end(self):
        from sklearn.metrics import accuracy_score, f1_score, recall_score

        y_pred = torch.cat(self._val_predictions).cpu().numpy()
        y_true = torch.cat(self._val_targets).cpu().numpy()
        self.log("val_accuracy", accuracy_score(y_true, y_pred), prog_bar=True)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        self.log("val_macro_f1", float(macro_f1), prog_bar=True)
        recalls = recall_score(
            y_true,
            y_pred,
            labels=list(range(len(self.hparams.classes))),
            average=None,
            zero_division=0,
        )
        for label, recall in zip(self.hparams.classes, recalls):
            self.log(f"val_recall_{label}", float(recall))

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
