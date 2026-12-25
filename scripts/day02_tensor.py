import torch

device = torch.device("cpu")

print("PyTorch:", torch.__version__)
print("Device:", device)

scalar = torch.tensor(5)

vector = torch.tensor([1, 2, 3])

matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print("\n--- Tensor ---")

print("Scalar:", scalar)
print("Shape:", scalar.shape)

print("Vector:", vector)
print("Shape:", vector.shape)

print("Matrix:", matrix)
print("Shape:", matrix.shape)

print(matrix.ndim) #차원의 개수
print(matrix.numel()) # 원소 개수
print(matrix.dtype) # 자료형

print("\n--- Batch Tensor ---")

x = torch.arange(24).reshape(2, 3, 4)

print(x)
print("Shape:", x.shape)

assert x.shape == (2, 3, 4)

print("\n--- Matmul ---")

a = torch.tensor([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0]
], device=device)

b = torch.tensor([
    [1.0, 2.0],
    [3.0, 4.0],
    [5.0, 6.0]
], device=device)

c = a @ b #torch.matmul(a,b) 와 같음

print(c)
print("Shape:", c.shape)

expected = torch.tensor([
    [22.0, 28.0],
    [49.0, 64.0]
])

assert c.shape == (2, 2)

torch.testing.assert_close(c.cpu(), expected)

print("Matmul test: PASS")

print("\n--- Broadcasting ---")

x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
], device=device)

bias = torch.tensor(
    [10, 20, 30],
    device=device
)

result = x + bias

print(result)
print("Shape:", result.shape)

assert result.shape == (2, 3)

expected = torch.tensor([
    [11, 22, 33],
    [14, 25, 36]
])

torch.testing.assert_close(result.cpu(), expected)

print("Broadcasting test: PASS")

print("\n--- Reshape and Transpose ---")

x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
], device=device)

reshaped = x.reshape(3, 2)

print("Reshape:")
print(reshaped)

assert reshaped.shape == (3, 2)

y = x.transpose(0, 1)

print("Transpose:")
print(y)

assert y.shape == (3, 2)

print("Contiguous:", y.is_contiguous())
print("Stride:", y.stride())

# 방법 1
fixed = y.contiguous().view(-1)

# 방법 2
fixed2 = y.reshape(-1)

print("Fixed:", fixed)
print("Fixed2:", fixed2)

expected = torch.tensor([1, 4, 2, 5, 3, 6])

torch.testing.assert_close(fixed.cpu(), expected)
torch.testing.assert_close(fixed2.cpu(), expected)

print("Contiguous test: PASS")

print("\n--- Autograd ---")

x = torch.tensor(
    3.0,
    device=device,
    requires_grad=True
)

y = x ** 2

print("x:", x.item())
print("y:", y.item())

y.backward()

print("Gradient:", x.grad.item())

expected = torch.tensor(6.0)

torch.testing.assert_close(
    x.grad.cpu(),
    expected
)

print("Autograd test: PASS")