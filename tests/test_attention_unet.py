import torch

from models.attention_unet import AttentionUNet

from models.unet import UNet

def test_attention_unet():

    model = AttentionUNet(
        in_channels=3,
        num_classes=1
    )

    x = torch.randn(
        2,
        3,
        256,
        256
    )

    y = model(x)

    print(f"Input Shape : {x.shape}")
    print(f"Output Shape: {y.shape}")

    assert y.shape == (
        2,
        1,
        256,
        256
    )

    print("Attention U-Net Test Passed ✅")


if __name__ == "__main__":
    test_attention_unet()