"""Siamese U-Net for bi-temporal change detection."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SiameseUNet(nn.Module):
    """Siamese U-Net for satellite change detection.

    Uses a shared encoder to process T1 and T2 images,
    then computes feature differences for the decoder.

    Args:
        in_channels: Number of spectral bands per image.
        num_classes: Number of change classes (default: 2 = change/no-change).
    """

    def __init__(self, in_channels: int = 13, num_classes: int = 2):
        super().__init__()

        # Shared encoder
        self.enc1 = ConvBlock(in_channels, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)
        self.pool = nn.MaxPool2d(2)

        # Decoder (processes concatenated/differenced features)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = ConvBlock(512, 256)  # 256 diff + 256 skip
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = ConvBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64)

        self.output = nn.Conv2d(64, num_classes, 1)

    def encoder(self, x):
        """Shared encoder forward pass."""
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        return e1, e2, e3, e4

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        """Forward pass with bi-temporal inputs.

        Args:
            t1: Image at time 1 (B, C, H, W).
            t2: Image at time 2 (B, C, H, W).

        Returns:
            Change prediction (B, num_classes, H, W).
        """
        # Shared encoder
        e1_t1, e2_t1, e3_t1, e4_t1 = self.encoder(t1)
        e1_t2, e2_t2, e3_t2, e4_t2 = self.encoder(t2)

        # Feature difference
        diff4 = torch.abs(e4_t2 - e4_t1)
        diff3 = torch.abs(e3_t2 - e3_t1)
        diff2 = torch.abs(e2_t2 - e2_t1)
        diff1 = torch.abs(e1_t2 - e1_t1)

        # Decoder
        d3 = self.dec3(torch.cat([self.up3(diff4), diff3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), diff2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), diff1], dim=1))

        return self.output(d1)
