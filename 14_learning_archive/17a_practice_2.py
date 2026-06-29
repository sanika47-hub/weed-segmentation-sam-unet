import cv2
import numpy as np
import matplotlib.pyplot as plt     

#read image
img1 = cv2.imread("1tree.jpg")
img2 = cv2.imread("1leaf_new.jpg")

#resize the second image to match the first image
img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

#convert to hsv
hsv = cv2.cvtColor(img1, cv2.COLOR_BGR2HSV)

#create a mask for green color
lower_green = np.array([40, 40, 40])
upper_green = np.array([80, 255, 255])

#apply the mask using bitwise_and
mask = cv2.inRange(hsv, lower_green, upper_green)
result = cv2.bitwise_and(img1, img2)

#save the result
plt.imshow(result)
plt.savefig("17b_masked_output.png")
