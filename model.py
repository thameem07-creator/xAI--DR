import torch.nn as nn
import torchvision.models as models


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Construct a ResNet50 classifier with a custom head."""
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

