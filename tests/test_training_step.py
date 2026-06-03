import torch

from models.unet import UNet
from models.attention_unet import AttentionUNet

from utils.losses import BCEDiceLoss


device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = UNet().to(device)

criterion = BCEDiceLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4
)

images = torch.randn(
    4,
    3,
    256,
    256
).to(device)

masks = torch.randint(
    0,
    2,
    (4, 1, 256, 256)
).float().to(device)

outputs = model(images)

loss = criterion(
    outputs,
    masks
)

optimizer.zero_grad()

loss.backward()

optimizer.step()

print(
    f"Training Step Successful "
    f"Loss={loss.item():.4f}"
)