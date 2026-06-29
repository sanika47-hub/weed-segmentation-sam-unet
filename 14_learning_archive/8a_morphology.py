import cv2
import numpy as np
import matplotlib.pyplot as plt

#read the image
img = cv2.imread("1leaf.jpg")

#convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#thresholding
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

#create a kernel for morphological operations
kernel = np.ones((2, 2), np.uint8)

#erosion
erosion = cv2.erode(thresh, kernel, iterations=1)

#dilation
dilation = cv2.dilate(thresh, kernel, iterations=1)

#save outputs
plt.imshow(erosion, cmap='gray')
plt.savefig("8b_erosion_output.png")

plt.figure()
plt.imshow(dilation, cmap='gray')
plt.savefig("8b_dilation_output.png")

print("Morphological operations completed and images saved")