import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"

TRAIN_IMAGE_DIR = DATA_DIR / "train_images"
TRAIN_MASK_DIR = DATA_DIR / "train_masks"

VAL_IMAGE_DIR = DATA_DIR / "val_images"
VAL_MASK_DIR = DATA_DIR / "val_masks"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

model = model.to(DEVICE)

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 256

NUM_WORKERS = 4
PIN_MEMORY = True

IN_CHANNELS = 3
NUM_CLASSES = 1

BATCH_SIZE = 4

LEARNING_RATE = 1e-4

NUM_EPOCHS = 30

SHUFFLE = True

RANDOM_SEED = 42

FEATURES = [64, 128, 256, 512]

SAVE_CHECKPOINT = True

CHECKPOINT_NAME = "best_model.pth"

USE_AMP = True

EARLY_STOPPING_PATIENCE = 7

THRESHOLD = 0.5

PRINT_EVERY = 10