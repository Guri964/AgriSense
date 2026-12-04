import torch
import torch.nn as nn
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights

class SEBlock(nn.Module):
    """Squeeze-and-Excitation attention block applied channel-wise."""
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class PlantDiseaseModel(nn.Module):
    """
    EfficientNet-B3 with custom Squeeze-and-Excitation attention mechanism.
    Fine-tuned for 38-class plant disease detection.
    """
    def __init__(self, num_classes=38):
        super(PlantDiseaseModel, self).__init__()
        # Load pretrained EfficientNet-B3
        self.base_model = efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
        
        in_features = self.base_model.classifier[1].in_features
        
        # Replace the classifier for 38 classes
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        
        # Explicit SE Attention block prior to pooling for discriminative features
        self.se = SEBlock(in_features)

    def forward(self, x):
        # Extract features
        x = self.base_model.features(x)
        # Apply SE Attention
        x = self.se(x)
        # Pool and Classify
        x = self.base_model.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.base_model.classifier(x)
        return x