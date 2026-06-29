import cv2
import numpy as np
import matplotlib.pyplot as plt

#read image
img = cv2.imread("1leaf.jpg")

#convert to HSV
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

#define green color range
lower_green = np.array([35, 40, 40])
upper_green = np.array([85, 255, 255])

#create a mask for green areas
mask = cv2.inRange(hsv, lower_green, upper_green)

#create kernel for morphological operations
kernel = np.ones((2, 2), np.uint8)

#apply morphological opening to remove small noise
cleaned_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

#show the cleaned mask
plt.imshow(cleaned_mask, cmap='gray')

#save the cleaned mask
plt.savefig("11b_cleaned_mask.png")
print("Cleaned mask saved")
