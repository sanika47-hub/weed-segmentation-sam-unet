import os
import shutil

# ORIGINAL PATHS

IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\images"

MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\generated_masks_all"

# CLEAN DATASET OUTPUT PATHS

CLEAN_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\clean_dataset\images"

CLEAN_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\clean_dataset\masks"

# REVIEW FOLDER FOR PROBLEM FILES

REVIEW_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\mismatch_review"

MISSING_IMAGE_REVIEW = os.path.join(REVIEW_FOLDER, "missing_mask_images")

EXTRA_MASK_REVIEW = os.path.join(REVIEW_FOLDER, "extra_masks")

# CREATE FOLDERS

os.makedirs(CLEAN_IMAGE_FOLDER, exist_ok=True)
os.makedirs(CLEAN_MASK_FOLDER, exist_ok=True)

os.makedirs(MISSING_IMAGE_REVIEW, exist_ok=True)
os.makedirs(EXTRA_MASK_REVIEW, exist_ok=True)

# GET IMAGE AND MASK FILES

image_files = [
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith(".jpg")
]

mask_files = [
    f for f in os.listdir(MASK_FOLDER)
    if f.lower().endswith(".png")
]

image_files = sorted(image_files)
mask_files = sorted(mask_files)

mask_set = set(mask_files)

image_expected_mask_set = set(
    os.path.splitext(image_file)[0] + ".png"
    for image_file in image_files
)

# COPY ONLY MATCHED IMAGE-MASK PAIRS

matched_count = 0
missing_count = 0

missing_images = []

for image_file in image_files:

    image_stem = os.path.splitext(image_file)[0]

    expected_mask_file = image_stem + ".png"

    image_path = os.path.join(IMAGE_FOLDER, image_file)

    mask_path = os.path.join(MASK_FOLDER, expected_mask_file)

    if expected_mask_file in mask_set:

        clean_image_path = os.path.join(CLEAN_IMAGE_FOLDER, image_file)

        clean_mask_path = os.path.join(CLEAN_MASK_FOLDER, expected_mask_file)

        shutil.copy2(image_path, clean_image_path)

        shutil.copy2(mask_path, clean_mask_path)

        matched_count += 1

    else:

        missing_images.append(image_file)

        review_image_path = os.path.join(MISSING_IMAGE_REVIEW, image_file)

        shutil.copy2(image_path, review_image_path)

        missing_count += 1

# FIND AND COPY EXTRA MASKS

extra_masks = []

for mask_file in mask_files:

    if mask_file not in image_expected_mask_set:

        extra_masks.append(mask_file)

        mask_path = os.path.join(MASK_FOLDER, mask_file)

        review_mask_path = os.path.join(EXTRA_MASK_REVIEW, mask_file)

        shutil.copy2(mask_path, review_mask_path)

# FINAL REPORT

print("Clean Dataset Created")

print("\nOriginal Images:", len(image_files))
print("Original Masks:", len(mask_files))

print("\nMatched Pairs Copied:", matched_count)
print("Images Without Matching Mask:", missing_count)
print("Extra Masks:", len(extra_masks))

print("\nMissing image files:")
for f in missing_images:
    print(f)

print("\nExtra mask files:")
for f in extra_masks:
    print(f)

print("\nClean image folder:")
print(CLEAN_IMAGE_FOLDER)

print("\nClean mask folder:")
print(CLEAN_MASK_FOLDER)

print("\nMismatch review folder:")
print(REVIEW_FOLDER)