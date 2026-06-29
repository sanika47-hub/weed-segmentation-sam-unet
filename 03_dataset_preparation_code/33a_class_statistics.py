import os
import json

annotation_folder = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\annotations"

class_count = {}

for file in os.listdir(annotation_folder):

    if file.endswith(".json"):

        path = os.path.join(annotation_folder, file)

        with open(path, "r") as f:
            data = json.load(f)

        for image_info in data.values():

            for region in image_info["regions"]:

                weed_class = region["region_attributes"]["class"]

                if weed_class not in class_count:
                    class_count[weed_class] = 0

                class_count[weed_class] += 1

print("\nClass Statistics\n")

for cls, count in sorted(class_count.items()):
    print(f"{cls} : {count}")