import os
import json

annotation_folder = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\annotations"

classes = set()

for file in os.listdir(annotation_folder):

    if file.endswith(".json"):

        path = os.path.join(annotation_folder, file)

        with open(path, "r") as f:
            data = json.load(f)

        for image_info in data.values():

            for region in image_info["regions"]:

                weed_class = region["region_attributes"]["class"]

                classes.add(weed_class)

print("\nClasses Found:\n")

for c in sorted(classes):
    print(c)

print("\nTotal Classes:", len(classes))