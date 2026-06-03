import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Conv -> BN -> ReLU -> Conv -> BN -> ReLU
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class DownBlock(nn.Module):
    """
    MaxPool -> DoubleConv
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    """
    Transposed Conv
    +
    Skip Connection
    +
    DoubleConv
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )

        self.conv = DoubleConv(
            out_channels * 2,
            out_channels
        )

    def forward(self, x, skip_connection):

        x = self.up(x)

        if x.shape[2:] != skip_connection.shape[2:]:

            x = F.interpolate(
                x,
                size=skip_connection.shape[2:],
                mode="bilinear",
                align_corners=False
            )

        x = torch.cat(
            (skip_connection, x),
            dim=1
        )

        x = self.conv(x)

        return x


class AttentionGate(nn.Module):
    """
    Attention Gate used in Attention U-Net
    """

    def __init__(
        self,
        gate_channels,
        skip_channels,
        inter_channels
    ):
        super().__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(
                gate_channels,
                inter_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(inter_channels)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(
                skip_channels,
                inter_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(inter_channels)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(
                inter_channels,
                1,
                kernel_size=1,
                bias=True
            ),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip):

        g1 = self.W_g(gate)
        x1 = self.W_x(skip)

        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return skip * psi


def initialize_weights(model):
    """
    He/Kaiming Initialization
    """

    for m in model.modules():

        if isinstance(m, nn.Conv2d):

            nn.init.kaiming_normal_(
                m.weight,
                mode="fan_out",
                nonlinearity="relu"
            )

            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

        elif isinstance(m, nn.BatchNorm2d):

            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

        elif isinstance(m, nn.ConvTranspose2d):

            nn.init.kaiming_normal_(
                m.weight,
                mode="fan_out",
                nonlinearity="relu"
            )