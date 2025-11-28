import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import time
import os

# Create a simple CNN
class Pruning_Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3)
        self.conv2 = nn.Conv2d(16, 32, 3)
        self.fc = nn.Linear(32 * 5 * 5, 10)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 32 * 5 * 5)
        return self.fc(x)

def get_size_mb(model):
    torch.save(model.state_dict(), "temp.pth")
    size = os.path.getsize("temp.pth") / 1e6
    os.remove("temp.pth")
    return size

def measure_time(model, x, runs=100):
    model.eval()
    with torch.no_grad():
        start = time.time()
        for _ in range(runs):
            model(x)
        return (time.time() - start) / runs * 1000

model = Pruning_Model()
x = torch.randn(1, 1, 28, 28)

print("Model size and inference:")
orig_size = get_size_mb(model)
orig_time = measure_time(model, x)
print(f"Size: {orig_size:.2f} MB")
print(f"Inference: {orig_time:.2f} ms")

for name, module in model.named_modules():
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        prune.l1_unstructured(module, name='weight', amount=0.5)
        prune.remove(module, 'weight')

print("\nPruned model size and inference:")
pruned_size = get_size_mb(model)
pruned_time = measure_time(model, x)
print(f"Size: {pruned_size:.2f} MB")
print(f"Inference: {pruned_time:.2f} ms")

print(f"\nSize reduction: {(1 - pruned_size/orig_size)*100:.1f}%")
print(f"Speed improvement: {(1 - pruned_time/orig_time)*100:.1f}%")