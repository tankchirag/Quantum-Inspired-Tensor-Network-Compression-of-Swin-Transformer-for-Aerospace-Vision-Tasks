import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import timm
import time
from tqdm import tqdm
import os

# ---------------------------
# Config
# ---------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
EPOCHS = 10
LR = 3e-4
NUM_CLASSES = 10
IMG_SIZE = 224

# ---------------------------
# Directories
# ---------------------------
os.makedirs("results", exist_ok=True)

# ---------------------------
# Dataset
# ---------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

dataset = datasets.EuroSAT(
    root="./data",
    download=True,
    transform=transform
)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# ---------------------------
# Model
# ---------------------------
model = timm.create_model(
    "swin_tiny_patch4_window7_224",
    pretrained=True,
    num_classes=NUM_CLASSES
).to(DEVICE)

# ---------------------------
# Optimizer & Loss
# ---------------------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

# ---------------------------
# Training & Eval
# ---------------------------
def train_one_epoch(model, loader):
    model.train()
    total_loss = 0.0

    for imgs, labels in tqdm(loader, leave=False):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total

# ---------------------------
# Training Loop (Timed)
# ---------------------------
best_acc = 0.0
epoch_times = []

for epoch in range(EPOCHS):
    start = time.time()
    loss = train_one_epoch(model, train_loader)
    acc = evaluate(model, val_loader)
    epoch_time = time.time() - start

    epoch_times.append(epoch_time)
    best_acc = max(best_acc, acc)

    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Loss: {loss:.4f} | Val Acc: {acc:.4f} | "
          f"Time: {epoch_time:.1f}s")

avg_epoch_time = sum(epoch_times) / len(epoch_times)

# ---------------------------
# Latency Benchmark
# ---------------------------
def benchmark_latency(model):
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)

    for _ in range(10):  # warm-up
        model(dummy)

    start = time.time()
    for _ in range(100):
        model(dummy)
    end = time.time()

    return (end - start) / 100

latency = benchmark_latency(model)

# ---------------------------
# Model Statistics
# ---------------------------
param_count = sum(p.numel() for p in model.parameters())

# Save model
model_path = "results/swin_baseline.pth"
torch.save(model.state_dict(), model_path)

model_size_mb = os.path.getsize(model_path) / (1024 ** 2)

# Optional GPU memory
gpu_mem_mb = None
if DEVICE == "cuda":
    gpu_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

# ---------------------------
# Save Metrics
# ---------------------------
with open("results/baseline_metrics.txt", "w") as f:
    f.write("Baseline Swin Transformer Metrics\n")
    f.write("---------------------------------\n")
    f.write(f"Best Val Accuracy: {best_acc:.4f}\n")
    f.write(f"Parameters: {param_count}\n")
    f.write(f"Model Size (MB): {model_size_mb:.2f}\n")
    f.write(f"Latency (ms): {latency * 1000:.2f}\n")
    f.write(f"Avg Epoch Time (s): {avg_epoch_time:.2f}\n")
    if gpu_mem_mb:
        f.write(f"Peak GPU Memory (MB): {gpu_mem_mb:.2f}\n")

print("\nBaseline metrics saved successfully.")
