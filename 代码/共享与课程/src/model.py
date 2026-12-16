"""Module A — Neural architectures for 52x52 3-channel wafer maps (SPEC v2.2 §3.1-3.2).

Implements:
- `resnet18`: Small-input adapted ResNet-18 (3x3 stride-1 conv1, Identity maxpool, 512->8 logits).
- `dcnet`: DC-Net-adapted 5-stage Deformable Convolutional Network (`torchvision.ops.DeformConv2d`)
  following Wang et al. (IEEE TSM 2020) reference `Junliangwangdhu/WaferMap`, adapted to 3-channel
  One-Hot input and raw 8-dim multi-label logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import resnet18
from torchvision.ops import DeformConv2d

from src import NUM_CLASSES


class SmallInputResNet18(nn.Module):
    """ResNet-18 adapted for 52x52 wafer maps (`52 -> 26 -> 13 -> 7`)."""

    arch_name = "resnet18"

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        backbone = resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        backbone.fc = nn.Linear(512, num_classes)
        self.backbone = backbone

    @property
    def layer4(self) -> nn.Sequential:
        return self.backbone.layer4

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.backbone.layer4[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class DeformBlock(nn.Module):
    """Offset prediction + DeformConv2d + BatchNorm + ReLU stage."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.offset_conv = nn.Conv2d(
            in_channels, 2 * 3 * 3, kernel_size=3, stride=stride, padding=1, bias=True
        )
        # Initialize offsets near zero for stable early training
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

        self.deform_conv = DeformConv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        offset = self.offset_conv(x)
        out = self.deform_conv(x, offset)
        return self.act(self.bn(out))


class DCNetAdapted(nn.Module):
    """DC-Net-adapted model based on Wang et al. (2020) official repository structure.

    Documented adaptation differences (SPEC v2.2 §3.2):
    1. Input: 3-channel One-Hot (3, 52, 52) instead of 1-channel integer intensity (52, 52, 1).
    2. Deformable operator: PyTorch `torchvision.ops.DeformConv2d` paired with explicit 3x3 offset
       prediction per stage (32 -> 64 -> 128 -> 256 -> 128 channels, strides 2,2,2,1,2) instead of
       TF1/Keras `ConvOffset2D_train` feature-resampling layer.
    3. Output head: GlobalAveragePooling2d + Linear(128 -> 8) returning raw logits (trained with
       BCEWithLogitsLoss under unified framework) instead of post-sigmoid Dense layer.
    """

    arch_name = "dcnet"

    def __init__(self, num_classes: int = NUM_CLASSES, base_channels: int = 32) -> None:
        super().__init__()
        c = base_channels
        self.stage1 = DeformBlock(3, c, stride=2)         # 52 -> 26
        self.stage2 = DeformBlock(c, c * 2, stride=2)     # 26 -> 13
        self.stage3 = DeformBlock(c * 2, c * 4, stride=2) # 13 -> 7
        self.stage4 = DeformBlock(c * 4, c * 8, stride=1) # 7 -> 7
        self.stage5 = DeformBlock(c * 8, c * 4, stride=2) # 7 -> 4
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(c * 4, num_classes)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.stage5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model(arch: str = "resnet18", num_classes: int = NUM_CLASSES) -> nn.Module:
    """Factory function for project architectures (`resnet18` or `dcnet`)."""
    key = arch.strip().lower()
    if key == "resnet18":
        return SmallInputResNet18(num_classes=num_classes)
    if key in ("dcnet", "dc_net", "dc-net"):
        return DCNetAdapted(num_classes=num_classes)
    raise ValueError(f"Unsupported architecture '{arch}'. Expected 'resnet18' or 'dcnet'.")
