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

#show the result
plt.imshow(ExG, cmap='gray')

#save the result
plt.savefig("9b_exg_output.png")
print("ExG index calculated and saved")