"""2D Fourier Neural Operator (FNO) surrogate for flood depth modeling."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """2D Fourier layer. Computes FFT, linear transform on lower modes, and Inverse FFT."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int = 16, modes2: int = 16):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        self.scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat)
        )

    def _compl_mul2d(self, input: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batchsize, _, size_x, size_y = x.shape
        orig_dtype = x.dtype

        # Compute Fourier coefficients in float32 for cuFFT dimension flexibility
        x_float = x.float()
        x_ft = torch.fft.rfft2(x_float)

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(
            batchsize,
            self.out_channels,
            x_ft.size(-2),
            x_ft.size(-1),
            device=x.device,
            dtype=torch.cfloat,
        )

        m1 = min(self.modes1, x_ft.size(-2) // 2)
        m2 = min(self.modes2, x_ft.size(-1))

        out_ft[:, :, :m1, :m2] = self._compl_mul2d(x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self._compl_mul2d(x_ft[:, :, -m1:, :m2], self.weights2[:, :, -m1:, :m2])

        # Return to physical space
        x_out = torch.fft.irfft2(out_ft, s=(size_x, size_y))
        return x_out.to(orig_dtype)


class FloodFNO2d(nn.Module):
    """Fourier Neural Operator for flood depth prediction."""

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 1,
        modes1: int = 16,
        modes2: int = 16,
        width: int = 32,
    ):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width

        # 1. Lifting layer (in_channels -> width)
        self.p = nn.Conv2d(in_channels, self.width, kernel_size=1)

        # 2. Fourier layers
        self.conv0 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv1 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv2 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv3 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)

        self.w0 = nn.Conv2d(self.width, self.width, kernel_size=1)
        self.w1 = nn.Conv2d(self.width, self.width, kernel_size=1)
        self.w2 = nn.Conv2d(self.width, self.width, kernel_size=1)
        self.w3 = nn.Conv2d(self.width, self.width, kernel_size=1)

        # 3. Projection layers (width -> 128 -> out_channels)
        self.q = nn.Sequential(
            nn.Conv2d(self.width, 128, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(128, out_channels, kernel_size=1),
            nn.ReLU(),  # Enforce depth >= 0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.p(x)

        x1 = self.conv0(x) + self.w0(x)
        x = F.gelu(x1)

        x2 = self.conv1(x) + self.w1(x)
        x = F.gelu(x2)

        x3 = self.conv2(x) + self.w2(x)
        x = F.gelu(x3)

        x4 = self.conv3(x) + self.w3(x)
        x = F.gelu(x4)

        x = self.q(x)
        return x
