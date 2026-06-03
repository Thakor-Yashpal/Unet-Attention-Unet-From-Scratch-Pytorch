import os
import cv2
import numpy as np
import torch

from torch.utils.data import Dataset


class SegmentationDataset(Dataset):

    def __init__(
        self,
        image_dir,
        mask_dir,
        transform=None
    ):

        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        self.images = sorted(
            os.listdir(image_dir)
        )

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        image_name = self.images[index]

        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        mask_path = os.path.join(
            self.mask_dir,
            image_name
        )

        # Read image
        image = cv2.imread(image_path)

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Read mask
        mask = cv2.imread(
            mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        # Binary mask
        mask = (mask > 0).astype(np.float32)

        if self.transform is not None:

            augmented = self.transform(
                image=image,
                mask=mask
            )

            image = augmented["image"]
            mask = augmented["mask"]

        # Convert to tensor if needed
        if not torch.is_tensor(mask):

            mask = torch.tensor(
                mask,
                dtype=torch.float32
            )

        # Add channel dimension
        mask = mask.unsqueeze(0)

        return image, mask