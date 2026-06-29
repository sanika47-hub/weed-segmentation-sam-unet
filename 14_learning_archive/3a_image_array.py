import numpy as np
import matplotlib.pyplot as plt

img = np.array([[0, 255],[255, 0]])

plt.imshow(img, cmap='gray')

plt.savefig("3b_output.png")

print("Image saved")