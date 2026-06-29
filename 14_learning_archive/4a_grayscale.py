import cv2
import matplotlib.pyplot as plt

img = cv2.imread("1leaf.jpg")

gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

print(gray.shape)

plt.imshow(gray, cmap='gray')

plt.savefig("4b_gray_output.png")

print("Gray image saved")