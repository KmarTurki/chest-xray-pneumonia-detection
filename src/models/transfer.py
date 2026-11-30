"""Approach B: Transfer learning with ImageNet-pretrained models."""

# TODO: Implement transfer learning model with feature extraction and fine-tuning support


class TransferCNN:
    """Transfer learning classifier wrapping a torchvision pretrained backbone."""

    def __init__(self, backbone_name: str = "resnet50", pretrained: bool = True,
                 num_classes: int = 2, freeze_backbone: bool = True):
        """Initialize the transfer learning model.

        Args:
            backbone_name: Name of torchvision backbone architecture.
            pretrained: Whether to load ImageNet pretrained weights.
            num_classes: Number of output target classes.
            freeze_backbone: Whether to freeze backbone weights for feature extraction.
        """
        # TODO: Load backbone, replace final classification layer, and configure freezing
        pass

    def forward(self, x):
        """Perform forward pass.

        Args:
            x: Input tensor of shape (batch_size, channels, height, width).
        """
        # TODO: Implement forward pass through backbone and classifier
        pass


def freeze_layers(model, freeze: bool = True):
    """Freeze or unfreeze backbone layers.

    Args:
        model: Model instance.
        freeze: Whether to freeze (True) or unfreeze (False) backbone weights.
    """
    # TODO: Set requires_grad on backbone parameters
    pass


def build_transfer_model(config: dict):
    """Instantiate a TransferCNN model using configuration settings.

    Args:
        config: Dictionary containing transfer learning hyperparameters.
    """
    # TODO: Build TransferCNN instance from configuration
    pass
