import torch.nn as nn
import timm

class DeepfakeDetectorTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = timm.create_model('convnextv2_large.fcmae_ft_in22k_in1k', pretrained=False)

        self.model.head.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.model.head.fc.in_features, 1)
        )

    def forward(self, x):
        return self.model(x)