import os
import cv2
import numpy as np

# FINAL DATASET PATH

FINAL_DATASET_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset"

# VALID MASK VALUES
VALID_VALUES = {0, 1, 2, 3}

# SPLITS

splits = ["train", "valid", "test"]

# AUDIT EACH SPLIT

for split in splits:

    print("\n" + "=" * 50)
    print(split.upper(), "SPLIT")
    print("=" * 50)

    image_folder = os.path.join(
        FINAL_DATASET_FOLDER,
        split,
        "images"
    )

    mask_folder = os.path.join(
        FINAL_DATASET_FOLDER,
        split,
        "masks"
    )

    image_files = sorted([
        f for f in os.listdir(image_folder)
        if f.lower().endswith(".jpg")
    ])

    mask_files = sorted([
        f for f in os.listdir(mask_folder)
        if f.lower().endswith(".png")
    ])

    mask_set = set(mask_files)

    print("Images:", len(image_files))
    print("Masks:", len(mask_files))

    # CHECK MISSING MASKS

    missing_masks = []

    for image_file in image_files:

        image_stem = os.path.splitext(image_file)[0]

        expected_mask = image_stem + ".png"

        if expected_mask not in mask_set:
            missing_masks.append(expected_mask)

    print("Missing Masks:", len(missing_masks))

    if len(missing_masks) > 0:
        print("First few missing masks:")
        print(missing_masks[:10])

    # CHECK INVALID AND EMPTY MASKS

    invalid_masks = []
    empty_masks = []

    class_pixel_count = {
        0: 0,
        1: 0,
        2: 0,
        3: 0
    }

    for mask_file in mask_files:

        mask_path = os.path.join(
            mask_folder,
            mask_file
        )

        mask = cv2.imread(mask_path, 0)

        if mask is None:
            invalid_masks.append(mask_file)
            continue

        unique_values, counts = np.unique(
            mask,
            return_counts=True
        )

        unique_set = set(unique_values.tolist())

        if not unique_set.issubset(VALID_VALUES):
            invalid_masks.append(mask_file)

        if unique_set == {0}:
            empty_masks.append(mask_file)

        for value, count in zip(unique_values, counts):

            value = int(value)
            count = int(count)

            if value in class_pixel_count:
                class_pixel_count[value] += count

    print("Invalid Masks:", len(invalid_masks))

    if len(invalid_masks) > 0:
        print("First few invalid masks:")
        print(invalid_masks[:10])

    print("Empty Masks:", len(empty_masks))

    if len(empty_masks) > 0:
        print("First few empty masks:")
        print(empty_masks[:10])

    print("\nClass Pixel Counts:")
    print("Background:", class_pixel_count[0])
    print("Carpetweed:", class_pixel_count[1])
    print("Morningglory:", class_pixel_count[2])
    print("Palmer Amaranth:", class_pixel_count[3])


print("\nFinal Split Audit Complete")