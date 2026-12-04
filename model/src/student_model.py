import torch.nn as nn
from torchvision.models import mobilenet_v3_large


class DeepfakeDetectorStudent(nn.Module):
    """MobileNetV3-Large binary classifier that returns one raw logit."""

    def __init__(self):
        super().__init__()
        self.model = mobilenet_v3_large(weights=None)
        in_features = self.model.classifier[3].in_features
        self.model.classifier[3] = nn.Linear(in_features, 1)

    def forward(self, x):
        return self.model(x)
