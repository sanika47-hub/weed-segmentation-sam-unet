import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('1leaf.jpg')

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#normal blur
blur = cv2.blur(img_rgb, (15, 15))

#gaussian blur
gaussian_blur = cv2.GaussianBlur(img_rgb, (15, 15), 0)

#median blur
median_blur = cv2.medianBlur(img_rgb, 15)

plt.imshow(blur)
plt.savefig('18b_blur.jpg')

plt.imshow(gaussian_blur)
plt.savefig('18b_gaussian_blur.jpg')

plt.imshow(median_blur)
plt.savefig('18b_median_blur.jpg')

print("filtering done and saved as images.")