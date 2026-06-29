import os
import cv2
import torch
import numpy as np

from torch.utils.data import Dataset

# DATASET CLASS

class WeedSegmentationDataset(Dataset):

    def __init__(self, image_folder, mask_folder, image_size=256):

        self.image_folder = image_folder

        self.mask_folder = mask_folder

        self.image_size = image_size

        self.image_files = [
            f for f in os.listdir(image_folder)
            if f.lower().endswith(".jpg")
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

        # READ IMAGE

        image = cv2.imread(image_path)

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # READ MASK

        mask = cv2.imread(mask_path, 0)

        # RESIZE IMAGE AND MASK

        image = cv2.resize(
            image,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR
        )

        mask = cv2.resize(
            mask,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST
        )

        # NORMALIZE IMAGE

        image = image / 255.0

        # CONVERT TO TENSORS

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

# TEST DATASET CLASS

if __name__ == "__main__":

    TRAIN_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\train\images"

    TRAIN_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\train\masks"

    dataset = WeedSegmentationDataset(
        image_folder=TRAIN_IMAGE_FOLDER,
        mask_folder=TRAIN_MASK_FOLDER,
        image_size=256
    )

    print("Total training samples:", len(dataset))

    image, mask = dataset[0]

    print("Image tensor shape:", image.shape)
    print("Mask tensor shape:", mask.shape)

    print("Image dtype:", image.dtype)
    print("Mask dtype:", mask.dtype)

    print("Image min value:", image.min())
    print("Image max value:", image.max())

    print("Mask unique values:", torch.unique(mask))