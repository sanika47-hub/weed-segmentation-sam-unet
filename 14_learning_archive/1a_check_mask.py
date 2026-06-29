import cv2
import numpy as np
import matplotlib.pyplot as plt

mask = cv2.imread('train/34_jpg.rf.0207bc9547f1936f4fb26f20cb148995_mask.png', 0)

print(np.unique(mask))

plt.imshow(mask, cmap='nipy_spectral')

plt.colorbar()
plt.show()