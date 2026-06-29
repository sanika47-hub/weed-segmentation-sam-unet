import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import albumentations as A

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

# CUSTOM DATASET CLASS

class WeedDataset(Dataset):

    def __init__(
        self,
        image_dir,
        mask_dir,
        transform=None
    ):

        # STORE IMAGE FOLDER
        self.image_dir = image_dir

        # STORE MASK FOLDER
        self.mask_dir = mask_dir

        self.transform = transform

        # GET ALL IMAGE NAMES
        self.images = os.listdir(
            image_dir
        )

    # TOTAL NUMBER OF IMAGES

    def __len__(self):

        return len(self.images)

    # GET SINGLE IMAGE + MASK

    def __getitem__(self, index):

        # IMAGE NAME
        image_name = self.images[index]

        # FULL IMAGE PATH
        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        # MASK NAME
        mask_name = image_name.replace(
            ".jpg",
            ".png"
        )

        # FULL MASK PATH
        mask_path = os.path.join(
            self.mask_dir,
            mask_name
        )

        # READ IMAGE

        image = cv2.imread(
            image_path
        )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # READ MASK

        mask = cv2.imread(
            mask_path,
            0
        )

        # RESIZE IMAGE

        image = cv2.resize(
            image,
            (256,256),
            interpolation=cv2.INTER_LINEAR
        )

        # RESIZE MASK

        mask = cv2.resize(
            mask,
            (256,256),
            interpolation=cv2.INTER_NEAREST
        )

        if self.transform:

            augmented = self.transform(
                image=image,
                mask=mask
            )

            image = augmented["image"]
            mask = augmented["mask"]

        # NORMALIZE IMAGE

        image = image / 255.0

        # IMAGE -> TENSOR

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        # CHANGE:
        # (H,W,C) -> (C,H,W)

        image = image.permute(
            2,
            0,
            1
        )

        # MASK -> TENSOR

        mask = torch.tensor(
            mask,
            dtype=torch.long
        )

        return image, mask

Train_transform = A.Compose([
    A.HorizontalFlip(
        p=0.5
    ),

    A.Rotate(
        limit=30,
        p=0.5
    )
])

# CREATE DATASET OBJECT

dataset = WeedDataset(
    image_dir="Dataset/Train/images",
    mask_dir="Dataset/Train/masks",
    transform=Train_transform
)

# CREATE DATALOADER

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

# LOOP THROUGH BATCHES

for images, masks in loader:

    print(
        "Image Batch Shape :",
        images.shape
    )

    print(
        "Mask Batch Shape :",
        masks.shape
    )

    print(
        "Mask Values :",
        torch.unique(masks)
    )

    # FIRST IMAGE

    plt.figure(figsize=(10,5))

    # FIRST RGB IMAGE
    plt.subplot(1,2,1)

    plt.imshow(
        images[0].permute(1,2,0)
    )

    plt.title("First Image")

    # FIRST MASK
    plt.subplot(1,2,2)

    plt.imshow(
        masks[0],
        cmap="nipy_spectral"
    )

    plt.title("First Mask")

    plt.colorbar()

    plt.show()

    # SECOND IMAGE

    plt.figure(figsize=(10,5))

    # SECOND RGB IMAGE
    plt.subplot(1,2,1)

    plt.imshow(
        images[1].permute(1,2,0)
    )

    plt.title("Second Image")

    # SECOND MASK
    plt.subplot(1,2,2)

    plt.imshow(
        masks[1],
        cmap="nipy_spectral"
    )

    plt.title("Second Mask")

    plt.colorbar()

    plt.show()

    break