import torch
import torch.nn as nn

from models.blocks import (
    DoubleConv,
    UpBlock,
    initialize_weights
)


class UNet(nn.Module):

    def __init__(
        self,
        in_channels=3,
        num_classes=1,
        features=[64, 128, 256, 512]
    ):
        super().__init__()

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # Encoder
        self.downs = nn.ModuleList()

        current_channels = in_channels

        for feature in features:

            self.downs.append(
                DoubleConv(
                    current_channels,
                    feature
                )
            )

            current_channels = feature

        # Bottleneck
        self.bottleneck = DoubleConv(
            features[-1],
            features[-1] * 2
        )

        # Decoder
        self.ups = nn.ModuleList()

        reversed_features = features[::-1]

        for feature in reversed_features:

            self.ups.append(
                UpBlock(
                    feature * 2,
                    feature
                )
            )

        # Final Segmentation Head
        self.final_conv = nn.Conv2d(
            features[0],
            num_classes,
            kernel_size=1
        )

        initialize_weights(self)

    def forward(self, x):

        skip_connections = []

        # Encoder
        for down in self.downs:

            x = down(x)

            skip_connections.append(x)

            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Reverse skip connections
        skip_connections = skip_connections[::-1]

        # Decoder
        for idx, up in enumerate(self.ups):

            skip = skip_connections[idx]

            x = up(x, skip)

        # Output mask logits
        x = self.final_conv(x)

        return x


def test():

    x = torch.randn(
        (2, 3, 256, 256)
    )

    model = UNet(
        in_channels=3,
        num_classes=1
    )

    preds = model(x)

    print("Input Shape :", x.shape)
    print("Output Shape:", preds.shape)

    assert preds.shape == (
        2,
        1,
        256,
        256
    )

    print("U-Net Test Passed ✅")


if __name__ == "__main__":
    test()