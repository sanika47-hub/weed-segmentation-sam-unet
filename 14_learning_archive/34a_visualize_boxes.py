import cv2
import json
import os

image_folder = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\images"

annotation_folder = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\annotations"

# Take first annotation file
json_file = os.listdir(annotation_folder)[0]

json_path = os.path.join(annotation_folder, json_file)

with open(json_path, "r") as f:
    data = json.load(f)

for image_info in data.values():

    filename = image_info["filename"]

    image_path = os.path.join(image_folder, filename)

    image = cv2.imread(image_path)

    for region in image_info["regions"]:

        box = region["shape_attributes"]

        x = int(box["x"])
        y = int(box["y"])
        w = int(box["width"])
        h = int(box["height"])

        weed_class = region["region_attributes"]["class"]

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            weed_class,
            (x, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

cv2.imwrite("34b_annotation_check.jpg", image)

print("Image saved successfully")