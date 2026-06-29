import cv2
import numpy as np
import matplotlib.pyplot as plt

#read the image
img = cv2.imread("1leaf.jpg")

#convert to HSV
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

#define green color range
lower_green = np.array([35, 40, 40])
upper_green = np.array([85, 255, 255])

#create a mask for green areas
mask = cv2.inRange(hsv, lower_green, upper_green)

#show the mask
plt.imshow(mask, cmap='gray')

#save the mask
plt.savefig("6b_vegetation_mask.png")

print("Vegetation mask saved")