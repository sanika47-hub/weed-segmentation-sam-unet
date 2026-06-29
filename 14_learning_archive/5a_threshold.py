import cv2
import matplotlib.pyplot as plt

img = cv2.imread("1leaf.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

_, thresh = cv2.threshold(gray,127, 255,cv2.THRESH_BINARY)

plt.imshow(thresh, cmap='gray')

plt.savefig("5b_threshold_output.png")

print("Threshold image saved")