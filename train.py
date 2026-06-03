import random
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import *

from dataset_loader.segmentation_dataset import SegmentationDataset

from models.unet import UNet
from models.attention_unet import AttentionUNet

from utils.losses import BCEDiceLoss
from utils.metrics import evaluate_batch


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_transforms():

    train_transform = A.Compose([
        A.Resize(
            IMAGE_HEIGHT,
            IMAGE_WIDTH
        ),

        A.HorizontalFlip(p=0.5),

        A.VerticalFlip(p=0.2),

        A.Rotate(
            limit=30,
            p=0.5
        ),

        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),

        ToTensorV2()
    ])

    val_transform = A.Compose([
        A.Resize(
            IMAGE_HEIGHT,
            IMAGE_WIDTH
        ),

        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),

        ToTensorV2()
    ])

    return train_transform, val_transform


def get_dataloaders():

    train_transform, val_transform = get_transforms()

    train_dataset = SegmentationDataset(
        image_dir=TRAIN_IMAGE_DIR,
        mask_dir=TRAIN_MASK_DIR,
        transform=train_transform
    )

    val_dataset = SegmentationDataset(
        image_dir=VAL_IMAGE_DIR,
        mask_dir=VAL_MASK_DIR,
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    return train_loader, val_loader


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler
):

    model.train()

    running_loss = 0.0

    loop = tqdm(loader)

    for images, masks in loop:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(
            enabled=USE_AMP
        ):

            outputs = model(images)

            loss = criterion(
                outputs,
                masks
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item()

        loop.set_postfix(
            loss=loss.item()
        )

    return running_loss / len(loader)


@torch.no_grad()
def validate(
    model,
    loader,
    criterion
):

    model.eval()

    val_loss = 0.0

    dice_scores = []
    iou_scores = []
    accuracies = []

    for images, masks in loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)

        loss = criterion(
            outputs,
            masks
        )

        val_loss += loss.item()

        metrics = evaluate_batch(
            outputs,
            masks
        )

        dice_scores.append(
            metrics["dice"]
        )

        iou_scores.append(
            metrics["iou"]
        )

        accuracies.append(
            metrics["accuracy"]
        )

    return {
        "loss":
            val_loss / len(loader),

        "dice":
            np.mean(dice_scores),

        "iou":
            np.mean(iou_scores),

        "accuracy":
            np.mean(accuracies)
    }


def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_dice
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict":
            model.state_dict(),
        "optimizer_state_dict":
            optimizer.state_dict(),
        "best_dice":
            best_dice
    }

    path = CHECKPOINT_DIR / CHECKPOINT_NAME

    torch.save(
        checkpoint,
        path
    )


def main():

    set_seed(RANDOM_SEED)

    print(f"Device: {DEVICE}")

    MODEL_NAME = "attention_unet"
    # MODEL_NAME = "unet"

    if MODEL_NAME == "unet":

        model = UNet(
            in_channels=IN_CHANNELS,
            num_classes=NUM_CLASSES,
            features=FEATURES
        )

    else:

        model = AttentionUNet(
            in_channels=IN_CHANNELS,
            num_classes=NUM_CLASSES,
            features=FEATURES
        )

    model = model.to(DEVICE)

    train_loader, val_loader = get_dataloaders()

    criterion = BCEDiceLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=USE_AMP
    )

    best_dice = 0.0

    for epoch in range(NUM_EPOCHS):

        print(
            f"\nEpoch "
            f"[{epoch+1}/{NUM_EPOCHS}]"
        )

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler
        )

        metrics = validate(
            model,
            val_loader,
            criterion
        )

        print(
            f"Train Loss: {train_loss:.4f}"
        )

        print(
            f"Val Loss: {metrics['loss']:.4f}"
        )

        print(
            f"Dice: {metrics['dice']:.4f}"
        )

        print(
            f"IoU: {metrics['iou']:.4f}"
        )

        print(
            f"Accuracy: "
            f"{metrics['accuracy']:.4f}"
        )

        if metrics["dice"] > best_dice:

            best_dice = metrics["dice"]

            save_checkpoint(
                model,
                optimizer,
                epoch,
                best_dice
            )

            print(
                "Best model saved."
            )


if __name__ == "__main__":
    main()