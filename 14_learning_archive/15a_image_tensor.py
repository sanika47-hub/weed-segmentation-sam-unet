from PIL import Image
from torchvision import transforms

#read image
img = Image.open("1leaf.jpg")

#create transform
transform = transforms.ToTensor()

#convert image to tensor
img_tensor = transform(img)

#print tensor shape
print("Image tensor shape:", img_tensor.shape)

#print the tensor
print("Image tensor:")
print(img_tensor)
