import os
import cv2
import numpy as np

# PATHS

IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\images"

MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\generated_masks_all"

# VALID CLASS VALUES

VALID_VALUES = {0, 1, 2, 3}

# GET IMAGE AND MASK FILES

image_files = [
    f for f in os.listdir(IMAGE_FOLDER)
    if f.endswith(".jpg")
]

mask_files = [
    f for f in os.listdir(MASK_FOLDER)
    if f.endswith(".png")
]

image_files = sorted(image_files)
mask_files = sorted(mask_files)

# BASIC COUNTS

print("Total Images:", len(image_files))
print("Total Masks:", len(mask_files))

# CHECK MISSING MASKS

missing_masks = []

for image_file in image_files:

    expected_mask_name = os.path.splitext(image_file)[0] + ".png"

    if expected_mask_name not in mask_files:
        missing_masks.append(expected_mask_name)


print("\nMissing Masks:", len(missing_masks))

if len(missing_masks) > 0:
    print("First few missing masks:")
    print(missing_masks[:10])

# CHECK MASK VALUES

invalid_masks = []
empty_masks = []

class_pixel_count = {
    0: 0,
    1: 0,
    2: 0,
    3: 0
}

for mask_file in mask_files:

    mask_path = os.path.join(MASK_FOLDER, mask_file)

    mask = cv2.imread(mask_path, 0)

    if mask is None:
        invalid_masks.append(mask_file)
        continue

    unique_values = set(np.unique(mask))

    # Check invalid pixel values
    if not unique_values.issubset(VALID_VALUES):
        invalid_masks.append(mask_file)

    # Check empty mask
    if unique_values == {0}:
        empty_masks.append(mask_file)

    # Count pixels of each class
    for value in VALID_VALUES:
        class_pixel_count[value] += np.sum(mask == value)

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

print("Background pixels:", class_pixel_count[0])
print("Carpetweed pixels:", class_pixel_count[1])
print("Morningglory pixels:", class_pixel_count[2])
print("Palmer Amaranth pixels:", class_pixel_count[3])


print("\nAudit Complete")