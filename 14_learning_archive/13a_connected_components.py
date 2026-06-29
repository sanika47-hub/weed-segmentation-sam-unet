import cv2
import numpy as np
import matplotlib.pyplot as plt

#read image
img = cv2.imread("1leaf_new.jpg")

#convert to HSV
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

#define green color range
lower_green = np.array([35, 40, 40])
upper_green = np.array([85, 255, 255])

#create a mask for green areas
mask = cv2.inRange(hsv, lower_green, upper_green)

#connected components analysis
num_labels, labels_im = cv2.connectedComponents(mask)
print("Number of connected components:", num_labels)

#show the labeled image
plt.imshow(labels_im, cmap='nipy_spectral')

#save the labeled image
plt.savefig("13b_connected_components.png")
print("Connected components image saved")