"""2D U-Net surrogate model for urban flood depth prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv2D -> GroupNorm -> GELU) * 2."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # Use GroupNorm with min(8, out_channels) groups for batch-size robustness
        num_groups = min(8, out_channels)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    """Downscaling with MaxPool2D then DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Up(nn.Module):
    """Upscaling then DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # Pad x1 if shapes don't perfectly match due to odd dimensions
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class FloodUNet(nn.Module):
    """U-Net architecture for flood depth estimation."""

    def __init__(self, in_channels: int = 5, out_channels: int = 1, base_features: int = 32):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        f = base_features
        self.inc = DoubleConv(in_channels, f)          # (B, f, H, W)
        self.down1 = Down(f, f * 2)                     # (B, 2f, H/2, W/2)
        self.down2 = Down(f * 2, f * 4)                 # (B, 4f, H/4, W/4)
        self.down3 = Down(f * 4, f * 8)                 # (B, 8f, H/8, W/8)

        self.up1 = Up(f * 8 + f * 4, f * 4)             # (B, 4f, H/4, W/4)
        self.up2 = Up(f * 4 + f * 2, f * 2)             # (B, 2f, H/2, W/2)
        self.up3 = Up(f * 2 + f, f)                     # (B, f, H, W)

        self.outc = nn.Conv2d(f, out_channels, kernel_size=1)
        # Non-negative depth activation
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        logits = self.outc(x)
        return self.relu(logits)
