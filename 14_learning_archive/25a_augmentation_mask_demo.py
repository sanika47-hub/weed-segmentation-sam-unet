import cv2
import matplotlib.pyplot as plt
import albumentations as A

image = cv2.imread(
    "Dataset/Train/images/28.jpg"
)

image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

mask = cv2.imread(
    "Dataset/Train/masks/28.png",
    0
)

transform = A.Compose([

    A.HorizontalFlip(p=1.0),

    A.Rotate(
        limit=30,
        p=1.0
    )

])

augmented = transform(
    image=image,
    mask=mask
)

augmented_image = augmented["image"]

augmented_mask = augmented["mask"]

plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.imshow(image)
plt.title("Original Image")

plt.subplot(2,2,2)
plt.imshow(mask,cmap="nipy_spectral")
plt.title("Original Mask")

plt.subplot(2,2,3)
plt.imshow(augmented_image)
plt.title("Augmented Image")

plt.subplot(2,2,4)
plt.imshow(
    augmented_mask,
    cmap="nipy_spectral"
)
plt.title("Augmented Mask")

plt.show()