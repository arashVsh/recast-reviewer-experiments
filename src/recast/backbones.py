from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class FeatureBackbone(nn.Module):
    """Classifier wrapper exposing four intermediate feature stages."""

    def __init__(self, name: str, num_classes: int = 10, pretrained: bool = False):
        super().__init__()
        self.name = name
        if name in {"resnet18", "resnet34"}:
            constructor = models.resnet18 if name == "resnet18" else models.resnet34
            if pretrained or num_classes == 101:
                weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
                network = constructor(weights=weights)
                network.fc = nn.Linear(network.fc.in_features, num_classes)
            else:
                network = constructor(weights=None, num_classes=num_classes)
                network.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
                network.maxpool = nn.Identity()
            self.network = network
            self.stage_channels = (64, 128, 256, 512)
            self._kind = "resnet"
        elif name == "mobilenet_v2":
            network = models.mobilenet_v2(weights=None, num_classes=num_classes)
            self.network = network
            self.stage_channels = (24, 32, 96, 1280)
            self._mobile_stages = (3, 6, 13, 18)
            self._kind = "mobilenet"
        elif name == "swin_t":
            weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
            self.network = models.swin_t(weights=weights)
            self.network.head = nn.Linear(self.network.head.in_features, num_classes)
            self.stage_channels = (96, 192, 384, 768)
            self._kind = "swin"
        else:
            raise ValueError(f"Unknown backbone: {name}")

    def forward_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self._kind == "resnet":
            net = self.network
            x = net.relu(net.bn1(net.conv1(x)))
            x = net.maxpool(x)
            outputs = []
            for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
                x = layer(x)
                outputs.append(x)
            return outputs

        if self._kind == "swin":
            outputs = []
            for index, layer in enumerate(self.network.features):
                x = layer(x)
                if index in (1, 3, 5, 7):
                    outputs.append(x.permute(0, 3, 1, 2))
            return outputs

        outputs = []
        for index, layer in enumerate(self.network.features):
            x = layer(x)
            if index in self._mobile_stages:
                outputs.append(x)
        if len(outputs) != 4:
            raise RuntimeError(f"Expected four MobileNetV2 stages, got {len(outputs)}")
        return outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._kind == "resnet":
            return self.logits_from_last_stage(self.forward_features(x)[-1])
        return self.network(x)

    def logits_from_last_stage(self, features: torch.Tensor) -> torch.Tensor:
        net = self.network
        if self._kind == "resnet":
            return net.fc(torch.flatten(net.avgpool(features), 1))
        if self._kind == "swin":
            features = net.norm(features.permute(0, 2, 3, 1))
            return net.head(features.mean(dim=(1, 2)))
        return net.classifier(torch.flatten(nn.functional.adaptive_avg_pool2d(features, 1), 1))


def freeze(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def load_backbone(name: str, checkpoint: str, device: str) -> FeatureBackbone:
    backbone = FeatureBackbone(name)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    backbone.load_state_dict(payload["model"])
    return backbone.to(device)
