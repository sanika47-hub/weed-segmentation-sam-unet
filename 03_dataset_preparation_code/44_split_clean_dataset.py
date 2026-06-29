import os
import random
import shutil

# INPUT CLEAN DATASET PATHS

CLEAN_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\clean_dataset\images"

CLEAN_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\clean_dataset\masks"

# OUTPUT FINAL DATASET PATH

OUTPUT_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset"

# SPLIT RATIOS
TRAIN_RATIO = 0.80
VALID_RATIO = 0.10
TEST_RATIO = 0.10

# RANDOM SEED
# This makes the split reproducible.
# Same seed = same train/valid/test split every time.

random.seed(42)

# CREATE FOLDERS

splits = ["train", "valid", "test"]

for split in splits:

    image_output_path = os.path.join(
        OUTPUT_FOLDER,
        split,
        "images"
    )

    mask_output_path = os.path.join(
        OUTPUT_FOLDER,
        split,
        "masks"
    )

    os.makedirs(image_output_path, exist_ok=True)

    os.makedirs(mask_output_path, exist_ok=True)

# GET CLEAN IMAGE FILES

image_files = [
    f for f in os.listdir(CLEAN_IMAGE_FOLDER)
    if f.lower().endswith(".jpg")
]

image_files = sorted(image_files)

print("Total clean images:", len(image_files))

# SHUFFLE IMAGES

random.shuffle(image_files)

# CALCULATE SPLIT COUNTS

total_images = len(image_files)

train_count = int(total_images * TRAIN_RATIO)
valid_count = int(total_images * VALID_RATIO)

train_files = image_files[:train_count]

valid_files = image_files[
    train_count : train_count + valid_count
]

test_files = image_files[
    train_count + valid_count :
]


print("Train count:", len(train_files))
print("Valid count:", len(valid_files))
print("Test count:", len(test_files))

# FUNCTION TO COPY FILES

def copy_split_files(file_list, split_name):

    for image_file in file_list:

        image_stem = os.path.splitext(image_file)[0]

        mask_file = image_stem + ".png"

        source_image_path = os.path.join(
            CLEAN_IMAGE_FOLDER,
            image_file
        )

        source_mask_path = os.path.join(
            CLEAN_MASK_FOLDER,
            mask_file
        )

        destination_image_path = os.path.join(
            OUTPUT_FOLDER,
            split_name,
            "images",
            image_file
        )

        destination_mask_path = os.path.join(
            OUTPUT_FOLDER,
            split_name,
            "masks",
            mask_file
        )

        if not os.path.exists(source_mask_path):
            print("Missing mask for:", image_file)
            continue

        shutil.copy2(
            source_image_path,
            destination_image_path
        )

        shutil.copy2(
            source_mask_path,
            destination_mask_path
        )

# COPY DATA

copy_split_files(train_files, "train")

copy_split_files(valid_files, "valid")

copy_split_files(test_files, "test")

# FINAL CHECK

print("\nFinal Dataset Created Successfully")

for split in splits:

    image_path = os.path.join(
        OUTPUT_FOLDER,
        split,
        "images"
    )

    mask_path = os.path.join(
        OUTPUT_FOLDER,
        split,
        "masks"
    )

    image_count = len([
        f for f in os.listdir(image_path)
        if f.lower().endswith(".jpg")
    ])

    mask_count = len([
        f for f in os.listdir(mask_path)
        if f.lower().endswith(".png")
    ])

    print(split.upper())
    print("Images:", image_count)
    print("Masks:", mask_count)
    print()