import cv2
import numpy as np
import matplotlib.pyplot as plt

#read the image
img = cv2.imread("1leaf.jpg")

#conver bgr to rgb
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#split the channels
R=img[:,:,0]
G=img[:,:,1]
B=img[:,:,2]

#Calculate ExG
ExG = 2*G - R - B

#convert ExG to uint8
ExG = np.uint8(ExG)

#apply thresholding
_, thresh = cv2.threshold(ExG, 127, 255, cv2.THRESH_BINARY)

#show the result
plt.imshow(thresh, cmap='gray')

#save the result
plt.savefig("10b_exg_threshold_output.png")
print("ExG threshold image saved")
