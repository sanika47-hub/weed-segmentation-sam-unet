import os
import cv2
import numpy as np


def check_folder(
    image_dir,
    mask_dir,
    folder_name
):

    print("\n")
    print("=" * 50)
    print(folder_name)
    print("=" * 50)

    images = os.listdir(image_dir)
    masks = os.listdir(mask_dir)

    print("Images :", len(images))
    print("Masks  :", len(masks))

    all_classes = set()

    missing_masks = []

    unreadable_masks = []

    for image_name in images:

        # Convert image name to mask name
        mask_name = image_name.replace(
            ".jpg",
            ".png"
        )

        # Check if mask exists
        if mask_name not in masks:

            missing_masks.append(
                mask_name
            )

            continue

        mask_path = os.path.join(
            mask_dir,
            mask_name
        )

        mask = cv2.imread(
            mask_path,
            0
        )

        # Check if mask can be read
        if mask is None:

            unreadable_masks.append(
                mask_name
            )

            continue

        values = np.unique(mask)

        for value in values:

            all_classes.add(
                int(value)
            )

    print("\nClass Values Found :")

    if len(all_classes) > 0:

        print(
            sorted(all_classes)
        )

    else:

        print(
            "No classes found."
        )

    print("\n")

    # Missing masks
    if len(missing_masks) == 0:

        print(
            "All images have masks."
        )

    else:

        print(
            "Missing Masks:"
        )

        for mask in missing_masks:

            print(mask)

    print("\n")

    # Corrupt masks
    if len(unreadable_masks) == 0:

        print(
            "All masks are readable."
        )

    else:

        print(
            "Unreadable Masks:"
        )

        for mask in unreadable_masks:

            print(mask)

# TRAIN

check_folder(
    "Dataset/Train/images",
    "Dataset/Train/masks",
    "TRAIN"
)

# VALID

check_folder(
    "Dataset/Valid/images",
    "Dataset/Valid/masks",
    "VALID"
)

# TEST

check_folder(
    "Dataset/Test/images",
    "Dataset/Test/masks",
    "TEST"
)