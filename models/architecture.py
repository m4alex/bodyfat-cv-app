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
            nn.Conv2d(
                hidden_ch,
                hidden_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=hidden_ch,
                bias=False,
            ),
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


class BFImageOnlyModel(nn.Module):
    def __init__(self, in_channels: int = 2):
        super().__init__()
        self.encoder = SharedEncoder(in_channels=in_channels)
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, front: torch.Tensor, side: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        del meta
        front_embed = self.encoder(front)
        side_embed = self.encoder(side)
        fused = torch.cat([front_embed, side_embed], dim=1)
        return self.head(fused).squeeze(1)


class BFRegressionModel(nn.Module):
    def __init__(self, in_channels: int = 2, meta_features: int = 5):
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
            meta = torch.zeros(front.size(0), 5, device=front.device, dtype=front.dtype)
        meta_embed = self.meta_encoder(meta)
        fused = torch.cat([fused, meta_embed], dim=1)
        return self.head(fused).squeeze(1)


class BFMetaOnlyMLP(nn.Module):
    def __init__(self, meta_features: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(meta_features, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, front: torch.Tensor, side: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        del front, side
        if meta is None:
            raise ValueError("Metadata-only model requires meta tensor.")
        return self.net(meta).squeeze(1)


class MeasurementRegressionModel(nn.Module):
    def __init__(self, in_channels: int = 2, num_targets: int = 8, meta_features: int = 5):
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
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_targets),
        )

    def forward(self, front: torch.Tensor, side: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        front_embed = self.encoder(front)
        side_embed = self.encoder(side)
        fused = torch.cat([front_embed, side_embed], dim=1)

        if meta is None:
            meta = torch.zeros(front.size(0), 5, device=front.device, dtype=front.dtype)

        meta_embed = self.meta_encoder(meta)
        fused = torch.cat([fused, meta_embed], dim=1)
        return self.head(fused)

class BFMeasurementMLP(nn.Module):
    def __init__(self, in_features: int, min_bf: float = 2.0, max_bf: float = 65.0):
        super().__init__()
        self.min_bf = float(min_bf)
        self.max_bf = float(max_bf)

        self.backbone = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.05),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.out(self.backbone(x)).squeeze(1)
        return self.min_bf + (self.max_bf - self.min_bf) * torch.sigmoid(raw)


MODEL_FACTORY = {
    "image_only": BFImageOnlyModel,
    "image_meta": BFRegressionModel,
    "meta_only_torch": BFMetaOnlyMLP,
    "measurement": MeasurementRegressionModel,
    "stage2_tabular": BFMeasurementMLP,
}


def build_model(model_kind: str, in_channels: int = 2, meta_features: int = 5) -> nn.Module:
    if model_kind == "image_only":
        return BFImageOnlyModel(in_channels=in_channels)
    if model_kind == "image_meta":
        return BFRegressionModel(in_channels=in_channels, meta_features=meta_features)
    if model_kind == "meta_only_torch":
        return BFMetaOnlyMLP(meta_features=meta_features)
    if model_kind == "measurement":
        raise ValueError("Use MeasurementRegressionModel directly because num_targets must be specified.")
    if model_kind == "stage2_tabular":
        raise ValueError("Use BFMeasurementMLP directly because in_features must be specified.")
    raise ValueError(f"Unknown model_kind: {model_kind}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)