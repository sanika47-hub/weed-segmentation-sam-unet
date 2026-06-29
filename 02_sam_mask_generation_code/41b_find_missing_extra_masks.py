import os
import json

# PATHS

IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\images"

MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\generated_masks_all"

ANNOTATION_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\annotations"

# GET FILES

image_files = sorted([
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith(".jpg")
])

mask_files = sorted([
    f for f in os.listdir(MASK_FOLDER)
    if f.lower().endswith(".png")
])

# EXPECTED MASK NAMES

expected_mask_files = [
    os.path.splitext(image_file)[0] + ".png"
    for image_file in image_files
]


image_set = set(expected_mask_files)
mask_set = set(mask_files)

# FIND MISSING AND EXTRA MASKS

missing_masks = sorted(list(image_set - mask_set))
extra_masks = sorted(list(mask_set - image_set))


print("Total Images:", len(image_files))
print("Total Masks:", len(mask_files))

print("\nMissing Masks:", len(missing_masks))
for f in missing_masks:
    print(f)

print("\nExtra Masks:", len(extra_masks))
for f in extra_masks:
    print(f)

# CHECK RELATED IMAGE + ANNOTATION INFO

print("\nChecking missing mask related images and annotations...\n")

for missing_mask in missing_masks:

    image_name = os.path.splitext(missing_mask)[0] + ".jpg"

    image_path = os.path.join(IMAGE_FOLDER, image_name)

    print("Missing mask:", missing_mask)
    print("Expected image:", image_name)
    print("Image exists:", os.path.exists(image_path))

    found_annotation = False

    for json_file in os.listdir(ANNOTATION_FOLDER):

        if not json_file.lower().endswith(".json"):
            continue

        json_path = os.path.join(ANNOTATION_FOLDER, json_file)

        with open(json_path, "r") as f:
            data = json.load(f)

        for image_info in data.values():

            if image_info["filename"] == image_name:

                found_annotation = True

                print("Annotation JSON:", json_file)
                print("Number of regions:", len(image_info["regions"]))

                classes = []

                for region in image_info["regions"]:
                    weed_class = region["region_attributes"]["class"]
                    classes.append(weed_class)

                print("Classes:", classes)

    print("Annotation found:", found_annotation)
    print("-" * 40)

# SEARCH FILES CONTAINING 413 OR 698

print("\nFiles containing 413 or 698:\n")

keywords = ["413", "698"]

for keyword in keywords:

    print("Keyword:", keyword)

    print("Images:")
    for f in image_files:
        if keyword in f:
            print(" ", f)

    print("Masks:")
    for f in mask_files:
        if keyword in f:
            print(" ", f)

    print("Annotations:")
    for f in os.listdir(ANNOTATION_FOLDER):
        if keyword in f:
            print(" ", f)

    print("-" * 40)
    