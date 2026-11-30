"""Approach A: Configurable Custom CNN architecture built from scratch."""

from typing import Any

import torch
import torch.nn as nn


class CustomCNN(nn.Module):
    """Configurable Convolutional Neural Network built from scratch for ablation studies.

    Convolutional blocks double the channel count at each stage
    (``base_filters * 2**i``) and downsample by 2x via MaxPool2d.
    """

    def __init__(
        self,
        num_blocks: int = 3,
        base_filters: int = 32,
        kernel_size: int = 3,
        dense_units: int = 128,
        dropout: float = 0.0,
        batch_norm: bool = False,
        pooling: str = "flatten",
        num_classes: int = 2,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
        if pooling not in {"flatten", "gap"}:
            raise ValueError(f"pooling must be 'flatten' or 'gap', got '{pooling}'")

        self.num_blocks = num_blocks
        self.base_filters = base_filters
        self.kernel_size = kernel_size
        self.dense_units = dense_units
        self.dropout = dropout
        self.batch_norm = batch_norm
        self.pooling = pooling
        self.num_classes = num_classes
        self.image_size = image_size

        blocks: list[nn.Module] = []
        in_channels = 3
        padding = kernel_size // 2

        for i in range(num_blocks):
            out_channels = base_filters * (2**i)
            layers: list[nn.Module] = [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    bias=not batch_norm,
                )
            ]
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            blocks.append(nn.Sequential(*layers))
            in_channels = out_channels

        self.features = nn.Sequential(*blocks)

        if pooling == "gap":
            self.pool: nn.Module = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
            flat_features = in_channels
        else:
            self.pool = nn.Flatten()
            spatial_dim = image_size // (2**num_blocks)
            if spatial_dim < 1:
                raise ValueError(
                    f"image_size={image_size} is too small for {num_blocks} pooling blocks"
                )
            flat_features = in_channels * spatial_dim * spatial_dim

        head: list[nn.Module] = [
            nn.Linear(flat_features, dense_units),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            head.append(nn.Dropout(p=dropout))
        head.append(nn.Linear(dense_units, num_classes))

        self.classifier = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning class logits of shape ``(B, num_classes)``."""
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model_from_config(config: dict[str, Any]) -> CustomCNN:
    """Instantiate a :class:`CustomCNN` from a configuration dictionary.

    Supports both ``num_blocks`` and ``num_conv_layers`` keys.
    """
    num_blocks = config.get("num_blocks", config.get("num_conv_layers", 3))
    return CustomCNN(
        num_blocks=int(num_blocks),
        base_filters=int(config.get("base_filters", 32)),
        kernel_size=int(config.get("kernel_size", 3)),
        dense_units=int(config.get("dense_units", 128)),
        dropout=float(config.get("dropout", 0.0)),
        batch_norm=bool(config.get("batch_norm", False)),
        pooling=str(config.get("pooling", "flatten")),
        num_classes=int(config.get("num_classes", 2)),
        image_size=int(config.get("image_size", 224)),
    )
