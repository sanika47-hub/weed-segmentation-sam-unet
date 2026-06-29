import cv2
import matplotlib.pyplot as plt
import albumentations as A

image = cv2.imread(
    "Dataset/Train/images/5.jpg"
)

image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

transform = A.Compose([

    A.RandomCrop(
        height=224,
        width=224,
        p=1.0
    ),

    A.HorizontalFlip(
        p=1.0
    ),

    A.Rotate(
        limit=20,
        p=1.0
    ),

    A.RandomBrightnessContrast(
        brightness_limit=0.2,
        contrast_limit=0.2,
        p=1.0
    ),

    A.Blur(
        blur_limit=5,
        p=1.0
    )

])

augmented = transform(
    image=image
)

augmented_image = augmented["image"]

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(image)
plt.title("Original")

plt.subplot(1,2,2)
plt.imshow(augmented_image)
plt.title("Augmented")

plt.show()