from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class ConvBNReLU6(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int = 1, groups: int = 1):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, se_ratio: float = 0.25):
        super().__init__()
        squeezed = max(1, int(channels * se_ratio))
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, squeezed, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(squeezed, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.avg(x)
        scale = self.fc1(scale)
        scale = self.act(scale)
        scale = self.fc2(scale)
        scale = self.gate(scale)
        return x * scale


class MBConv(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        expand_ratio: int,
        kernel_size: int,
        stride: int,
        use_se: bool,
        se_ratio: float = 0.25,
    ):
        super().__init__()
        hidden_ch = in_ch * expand_ratio
        self.use_residual = stride == 1 and in_ch == out_ch
        layers: List[nn.Module] = []

        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_ch, hidden_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_ch),
                nn.ReLU6(inplace=True),
            ])
        else:
            hidden_ch = in_ch

        layers.extend([
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2,
                      groups=hidden_ch, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.ReLU6(inplace=True),
        ])

        if use_se:
            layers.append(SqueezeExcitation(hidden_ch, se_ratio=se_ratio))

        layers.extend([
            nn.Conv2d(hidden_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            out = out + x
        return out


class SharedEncoder(nn.Module):
    def __init__(self, in_channels: int = 2):
        super().__init__()
        self.stem = ConvBNReLU6(in_channels, 16, kernel_size=3, stride=2)
        self.stage1 = nn.Sequential(MBConv(16, 16, expand_ratio=1, kernel_size=3, stride=1, use_se=False))
        self.stage2 = nn.Sequential(
            MBConv(16, 24, expand_ratio=4, kernel_size=3, stride=2, use_se=False),
            MBConv(24, 24, expand_ratio=3, kernel_size=3, stride=1, use_se=False),
        )
        self.stage3 = nn.Sequential(
            MBConv(24, 32, expand_ratio=3, kernel_size=5, stride=2, use_se=True),
            MBConv(32, 32, expand_ratio=3, kernel_size=5, stride=1, use_se=True),
        )
        self.stage4 = nn.Sequential(
            MBConv(32, 48, expand_ratio=4, kernel_size=3, stride=2, use_se=False),
            MBConv(48, 48, expand_ratio=4, kernel_size=3, stride=1, use_se=False),
        )
        self.stage5 = nn.Sequential(
            MBConv(48, 80, expand_ratio=6, kernel_size=5, stride=2, use_se=True),
            MBConv(80, 80, expand_ratio=6, kernel_size=5, stride=1, use_se=True),
        )
        self.projection = ConvBNReLU6(80, 320, kernel_size=1, stride=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embedding = nn.Sequential(nn.Linear(320, 128), nn.ReLU6(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.projection(x)
        x = self.pool(x).flatten(1)
        x = self.embedding(x)
        return x


class BFRegressionModel(nn.Module):
    def __init__(self, in_channels: int = 2, meta_features: int = 4):
        super().__init__()
        self.encoder = SharedEncoder(in_channels=in_channels)
        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_features, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.05),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(256 + 32, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, front: torch.Tensor, side: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        front_embed = self.encoder(front)
        side_embed = self.encoder(side)
        fused = torch.cat([front_embed, side_embed], dim=1)
        if meta is None:
            meta = torch.zeros(front.size(0), 4, device=front.device, dtype=front.dtype)
        meta_embed = self.meta_encoder(meta)
        fused = torch.cat([fused, meta_embed], dim=1)
        out = self.head(fused)
        return out.squeeze(1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
