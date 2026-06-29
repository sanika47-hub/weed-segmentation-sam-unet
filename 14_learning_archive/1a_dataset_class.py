import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import albumentations as A

# CUSTOM DATASET CLASS

class WeedDataset(Dataset):

    def __init__(
        self,
        image_dir,
        mask_dir,
        transform=None
    ):

        # STORE FOLDERS
        self.image_dir = image_dir

        self.mask_dir = mask_dir

        self.transform = transform

        # LIST OF IMAGE FILES
        self.images = os.listdir(
            image_dir
        )

    # TOTAL NUMBER OF IMAGES

    def __len__(self):

        return len(self.images)

    # GET SINGLE SAMPLE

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

        image = cv2.imread(image_path)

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

# CREATE DATASET OBJECT

dataset = WeedDataset(
    image_dir="Dataset/Train/images",
    mask_dir="Dataset/Train/masks"
)

# PRINT DATASET SIZE

print(
    "Dataset Size :",
    len(dataset)
)

# GET FIRST SAMPLE

image, mask = dataset[0]

# PRINT DETAILS

print(
    "Image Tensor Shape :",
    image.shape
)

print(
    "Mask Tensor Shape :",
    mask.shape
)

print(
    "Mask Values :",
    torch.unique(mask)
)

# DISPLAY

plt.figure(figsize=(10,5))

# IMAGE
plt.subplot(1,2,1)

plt.imshow(
    image.permute(1,2,0)
)

plt.title("Tensor Image")

# MASK
plt.subplot(1,2,2)

plt.imshow(
    mask,
    cmap="nipy_spectral"
)

plt.title("Tensor Mask")

plt.colorbar()

plt.show()