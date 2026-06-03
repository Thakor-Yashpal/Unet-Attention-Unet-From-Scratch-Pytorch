from models.unet import UNet
from models.attention_unet import AttentionUNet


def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


unet = UNet()

attention_unet = AttentionUNet()

print(
    f"UNet Parameters: "
    f"{count_parameters(unet):,}"
)

print(
    f"Attention UNet Parameters: "
    f"{count_parameters(attention_unet):,}"
)