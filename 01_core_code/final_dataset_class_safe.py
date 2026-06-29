import os
import torch
import numpy as np

from PIL import Image
from torch.utils.data import Dataset


class WeedSegmentationDataset(Dataset):

    def __init__(self, image_folder, mask_folder, image_size=256):

        self.image_folder = image_folder
        self.mask_folder = mask_folder
        self.image_size = image_size

        self.image_files = [
            file_name for file_name in os.listdir(image_folder)
            if file_name.lower().endswith(".jpg")
        ]

        self.image_files = sorted(self.image_files)


    def __len__(self):

        return len(self.image_files)


    def __getitem__(self, index):

        image_name = self.image_files[index]

        image_path = os.path.join(
            self.image_folder,
            image_name
        )

        mask_name = os.path.splitext(image_name)[0] + ".png"

        mask_path = os.path.join(
            self.mask_folder,
            mask_name
        )

        image = Image.open(image_path).convert("RGB")

        image = image.resize(
            (self.image_size, self.image_size),
            Image.BILINEAR
        )

        image = np.array(image)

        mask = Image.open(mask_path).convert("L")

        mask = mask.resize(
            (self.image_size, self.image_size),
            Image.NEAREST
        )

        mask = np.array(mask)

        image = image / 255.0

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        image = image.permute(2, 0, 1)

        mask = torch.tensor(
            mask,
            dtype=torch.long
        )

        return image, mask