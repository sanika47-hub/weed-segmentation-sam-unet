import os
import cv2
import numpy as np

# CLEAN DATASET PATHS

CLEAN_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\clean_dataset\images"

CLEAN_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\clean_dataset\masks"

# VALID MASK VALUES

VALID_VALUES = {0, 1, 2, 3}

# GET FILES

image_files = sorted([
    f for f in os.listdir(CLEAN_IMAGE_FOLDER)
    if f.lower().endswith(".jpg")
])

mask_files = sorted([
    f for f in os.listdir(CLEAN_MASK_FOLDER)
    if f.lower().endswith(".png")
])

mask_set = set(mask_files)


print("Clean Images:", len(image_files))
print("Clean Masks:", len(mask_files))

# CHECK IMAGE-MASK PAIRING

missing_masks = []

for image_file in image_files:

    expected_mask = os.path.splitext(image_file)[0] + ".png"

    if expected_mask not in mask_set:
        missing_masks.append(expected_mask)


print("\nMissing Masks:", len(missing_masks))

if len(missing_masks) > 0:
    print("First few missing masks:")
    print(missing_masks[:10])

# CHECK INVALID / EMPTY MASKS

invalid_masks = []
empty_masks = []

class_pixel_count = {
    0: 0,
    1: 0,
    2: 0,
    3: 0
}


print("\nChecking mask pixel values...\n")


for index, mask_file in enumerate(mask_files):

    mask_path = os.path.join(CLEAN_MASK_FOLDER, mask_file)

    mask = cv2.imread(mask_path, 0)

    if mask is None:
        invalid_masks.append(mask_file)
        continue

    unique_values, counts = np.unique(mask, return_counts=True)

    unique_set = set(unique_values.tolist())

    # Check invalid values
    if not unique_set.issubset(VALID_VALUES):
        invalid_masks.append(mask_file)

    # Check empty mask
    if unique_set == {0}:
        empty_masks.append(mask_file)

    # Count pixels using unique values
    for value, count in zip(unique_values, counts):

        value = int(value)
        count = int(count)

        if value in class_pixel_count:
            class_pixel_count[value] += count

    # Progress print
    if (index + 1) % 50 == 0:
        print("Checked masks:", index + 1, "/", len(mask_files))

# FINAL REPORT

print("\nInvalid Masks:", len(invalid_masks))

if len(invalid_masks) > 0:
    print("First few invalid masks:")
    print(invalid_masks[:10])


print("\nEmpty Masks:", len(empty_masks))

if len(empty_masks) > 0:
    print("First few empty masks:")
    print(empty_masks[:10])


print("\nClass Pixel Counts:")
print("Background:", class_pixel_count[0])
print("Carpetweed:", class_pixel_count[1])
print("Morningglory:", class_pixel_count[2])
print("Palmer Amaranth:", class_pixel_count[3])


print("\nClean Dataset Audit Complete")