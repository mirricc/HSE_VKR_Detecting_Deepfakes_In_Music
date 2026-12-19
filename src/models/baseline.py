import torch
import torch.nn as nn
from torchvision import models


class BaselineResNet(nn.Module):
    def __init__(self, num_classes=2, backbone="resnet18", pretrained=False):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        if backbone == "resnet18":
            base = models.resnet18(weights=weights)
        elif backbone == "resnet34":
            base = models.resnet34(weights=weights)
        elif backbone == "resnet50":
            base = models.resnet50(weights=weights)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        base.conv1 = nn.Conv2d(
            1, base.conv1.out_channels,
            kernel_size=base.conv1.kernel_size,
            stride=base.conv1.stride,
            padding=base.conv1.padding,
            bias=False,
        )
        base.fc = nn.Linear(base.fc.in_features, num_classes)
        self.backbone = base

    def forward(self, x):
        return self.backbone(x)


def get_model(name="resnet18", num_classes=2, pretrained=False):
    return BaselineResNet(num_classes=num_classes, backbone=name, pretrained=pretrained)


if __name__ == "__main__":
    model = get_model()
    x = torch.randn(2, 1, 80, 200)
    out = model(x)
    print(out.shape)
