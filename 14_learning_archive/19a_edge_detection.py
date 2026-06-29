import cv2
import matplotlib.pyplot as plt

img = cv2.imread('1leaf.jpg')

edges = cv2.Canny(img, 100, 200)

plt.imshow(edges, cmap='gray')
plt.savefig('19b_edges.jpg')

print("edge detection done and saved as 19b_edges.jpg.")