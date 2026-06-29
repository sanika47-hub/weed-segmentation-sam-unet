import torch

# Create a tensor
x = torch.tensor([[1, 2], [3, 4]])

# Print the tensor
print("Tensor x:")
print(x)

print(type(x))  # Output: <class 'torch.Tensor'>
print(x.shape)  # Output: torch.Size([2, 2])

print(x+2)
