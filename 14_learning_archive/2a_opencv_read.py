import cv2
import matplotlib.pyplot as plt

img = cv2.imread("leaf.jpg")

print("Shape:", img.shape)

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img)

plt.savefig("2_leaf_output.png")

print("Image saved")