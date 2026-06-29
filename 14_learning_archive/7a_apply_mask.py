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

#apply the mask to the original image
result = cv2.bitwise_and(img, img, mask=mask)

#convert result to RGB for displaying with matplotlib
result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

#show the result
plt.imshow(result_rgb)

#save the result
plt.savefig("7b_masked_image.png")
print("Masked image saved")