"""Model architectures and multi-head wrappers."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class Simple3DCNN(nn.Module):
    def __init__(self, in_channels: int = 1, dropout: float = 0.3):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.feature_dim = 256

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        return x.view(x.size(0), -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x)).squeeze(-1)


class _BasicBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(identity)
        return self.relu(out)


class ResNet3D18(nn.Module):
    def __init__(self, in_channels: int = 1, dropout: float = 0.3):
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, 1)
        self.feature_dim = 512

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = []
        layers.append(_BasicBlock3D(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(_BasicBlock3D(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.dropout(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x)).squeeze(-1)


class MultiHeadNoduleNet(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet3d18",
        in_channels: int = 1,
        dropout: float = 0.3,
        enable_regression_head: bool = False,
        enable_uncertainty_head: bool = False,
    ):
        super().__init__()
        if backbone == "simple3dcnn":
            self.backbone = Simple3DCNN(in_channels=in_channels, dropout=dropout)
        elif backbone == "resnet3d18":
            self.backbone = ResNet3D18(in_channels=in_channels, dropout=dropout)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        feat_dim = getattr(self.backbone, "feature_dim", 512)
        self.classification_head = nn.Linear(feat_dim, 1)
        self.regression_head = nn.Linear(feat_dim, 1) if enable_regression_head else None
        self.uncertainty_head = nn.Linear(feat_dim, 1) if enable_uncertainty_head else None

    def forward(self, x: torch.Tensor, return_dict: bool = True):
        features = self.backbone.forward_features(x)
        out = {
            "cls": self.classification_head(features).squeeze(-1),
            "features": features,
        }
        if self.regression_head is not None:
            out["reg"] = torch.sigmoid(self.regression_head(features)).squeeze(-1)
        if self.uncertainty_head is not None:
            out["unc"] = torch.nn.functional.softplus(self.uncertainty_head(features)).squeeze(-1)
        return out if return_dict else out["cls"]


def build_backbone(name: str, in_channels: int, dropout: float) -> nn.Module:
    return {
        "simple3dcnn": lambda: Simple3DCNN(in_channels=in_channels, dropout=dropout),
        "resnet3d18": lambda: ResNet3D18(in_channels=in_channels, dropout=dropout),
    }[name.lower()]()


def build_model(
    name: str,
    in_channels: int = 1,
    dropout: float = 0.3,
    task: str = "classification",
) -> nn.Module:
    task = task.lower()
    if task in {"classification", "multitask"}:
        return MultiHeadNoduleNet(
            backbone=name,
            in_channels=in_channels,
            dropout=dropout,
            enable_regression_head=task == "multitask",
            enable_uncertainty_head=False,
        )
    if task == "regression":
        return MultiHeadNoduleNet(
            backbone=name,
            in_channels=in_channels,
            dropout=dropout,
            enable_regression_head=True,
            enable_uncertainty_head=False,
        )
    if task == "uncertainty":
        return MultiHeadNoduleNet(
            backbone=name,
            in_channels=in_channels,
            dropout=dropout,
            enable_regression_head=False,
            enable_uncertainty_head=True,
        )
    raise ValueError(f"Unsupported task for model build: {task}")


def build_classifier_head_only(name: str, in_channels: int = 1, dropout: float = 0.3) -> nn.Module:
    model = build_model(name, in_channels=in_channels, dropout=dropout, task="classification")
    return model


def to_feature_dim(name: str, in_channels: int = 1, dropout: float = 0.3) -> Dict[str, int]:
    return {"feature_dim": getattr(build_backbone(name, in_channels, dropout), "feature_dim", 0)}
