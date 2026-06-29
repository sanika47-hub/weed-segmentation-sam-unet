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

#create kernel for morphological operations
kernel = np.ones((2, 2), np.uint8)

#apply morphological opening to remove small noise
cleaned_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

#find contours in the cleaned mask
contours,_ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#draw contours
cv2.drawContours(img, contours, -1, (0, 255, 0), 2)

#convert for display
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#show output
plt.imshow(img_rgb)

#save output
plt.savefig("12b_contours_output.png")
print("Contours image saved")
