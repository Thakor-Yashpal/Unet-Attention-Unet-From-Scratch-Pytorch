import time
import torch

from models.unet import UNet


device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = UNet().to(device)

x = torch.randn(
    1,
    3,
    256,
    256
).to(device)

# Warmup
for _ in range(10):
    _ = model(x)

torch.cuda.synchronize()

start = time.time()

for _ in range(100):
    _ = model(x)

torch.cuda.synchronize()

end = time.time()

print(
    f"Average Inference Time: "
    f"{(end-start)/100:.4f} sec"
)