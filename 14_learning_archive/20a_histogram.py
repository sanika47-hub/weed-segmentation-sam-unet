import cv2
import matplotlib.pyplot as plt

#read gray scale image
img = cv2.imread("1leaf.jpg", 0)

#calculate histogram
hist = cv2.calcHist([img], [0], None, [256], [0, 256])

#plot histogram
plt.plot(hist)

plt.title("Grayscale Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.savefig("20b_histogram.png")
print("Histogram saved as 20b_histogram.png")