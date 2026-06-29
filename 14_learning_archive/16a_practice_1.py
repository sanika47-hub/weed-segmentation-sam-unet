import cv2
import numpy as np
import matplotlib.pyplot as plt

#read image
img = cv2.imread("1tree.jpg")

#convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 

#apply thresholding to create a binary image
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)    

#kernel for morphological operations
kernel = np.ones((2,2), np.uint8)

#opening operation to remove noise
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

#save cleaned binary image
plt.imshow(opening, cmap='gray')
plt.savefig("16b_binary_output.png")



print("Binary image saved")
