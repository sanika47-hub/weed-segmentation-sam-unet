import os

image_folder = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\images"
annotation_folder = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\annotations"

images = [
    f for f in os.listdir(image_folder)
    if f.endswith(".jpg")
]

annotations = [
    f for f in os.listdir(annotation_folder)
    if f.endswith(".json")
]

print("Total Images:", len(images))
print("Total Annotations:", len(annotations))