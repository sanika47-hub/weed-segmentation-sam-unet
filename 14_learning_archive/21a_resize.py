import cv2
import matplotlib.pyplot as plt

img = cv2.imread('1leaf.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#resize image
resized_img = cv2.resize(img, (1000, 1000), interpolation=cv2.INTER_NEAREST)

#IMG SHAPE
print("Original image shape:", img.shape)

#resized image shape
print("Resized image shape:", resized_img.shape)

plt.imshow(resized_img)
plt.savefig("21b_resized_image.png")
print("Resized image saved as 21b_resized_image.png")