"""ResNet-18 visual backbone (torchvision / timm parameter names) with optional LoRA adapters.

Weights: timm resnet18_a1_0 (ImageNet, Apache-2.0), downloaded by ``scripts/download_weights.py``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LoRAConv2d(nn.Module):
    """y = conv(x) + (alpha / r) * B(A(x)), with A a conv of the same kernel/stride to r channels
    and B a 1x1 conv back to the output channels (B initialised to zero: starts as the base)."""

    def __init__(self, base: nn.Conv2d, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Conv2d(base.in_channels, rank, base.kernel_size, base.stride, base.padding, bias=False)
        self.B = nn.Conv2d(rank, base.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.B(self.A(x))


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.downsample is None else self.downsample(x)))


class ResNet18(nn.Module):
    """Feature extractor: returns the layer-4 map (B, 512, H/32, W/32) (or layer 3 with ``upto=3``)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def stem(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool(F.relu(self.bn1(self.conv1(x))))

    def forward(self, images_uint8: torch.Tensor, upto: int = 4, start: int = 0) -> torch.Tensor:
        """images: (B, H, W, 3) uint8 (start=0), or a layer-``start`` feature map."""
        if start == 0:
            x = images_uint8.permute(0, 3, 1, 2).float() / 255.0
            x = (x - self.mean) / self.std
            x = self.layer1(self.stem(x))
            start = 1
        else:
            x = images_uint8
        for k in range(start + 1, upto + 1):
            x = getattr(self, f"layer{k}")(x)
        return x

    def load_pretrained(self, path: str) -> None:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        missing = [m for m in missing if not m.endswith(("mean", "std"))]
        if missing or unexpected:
            raise RuntimeError(f"weight mismatch: missing {missing}, unexpected {unexpected}")

    def add_lora(self, layers: tuple[str, ...] = ("layer4",), rank: int = 8, alpha: float = 16.0) -> int:
        """Wrap every 3x3 conv in the given stages with LoRA; returns the number of LoRA params."""
        n = 0
        for lname in layers:
            for block in getattr(self, lname):
                for cname in ("conv1", "conv2"):
                    lora = LoRAConv2d(getattr(block, cname), rank, alpha)
                    setattr(block, cname, lora)
                    n += sum(p.numel() for p in (lora.A.weight, lora.B.weight))
        return n
