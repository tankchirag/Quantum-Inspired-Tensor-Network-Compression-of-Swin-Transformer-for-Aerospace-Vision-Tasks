import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import time
from tqdm import tqdm
import os

from models.swin_tt import create_swin_tt

# ---------------------------
# Config
# ---------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
EPOCHS = 10
LR = 3e-4
NUM_CLASSES = 10
IMG_SIZE = 224
TT_RANK = 8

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

dataset = datasets.EuroSAT("./data", download=True, transform=transform)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# ---------------------------
# Model
# ---------------------------
model = create_swin_tt(
    num_classes=NUM_CLASSES,
    tt_rank=TT_RANK,
    pretrained=True
).to(DEVICE)

# ---------------------------
# Optimizer & Loss
# ---------------------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

# ---------------------------
# Train & Eval
# ---------------------------
def train_one_epoch(model, loader):
    model.train()
    total_loss = 0
    for x, y in tqdm(loader, leave=False):
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total

# ---------------------------
# Training Loop
# ---------------------------
epoch_times = []
best_acc = 0

for epoch in range(EPOCHS):
    start = time.time()
    loss = train_one_epoch(model, train_loader)
    acc = evaluate(model, val_loader)
    epoch_time = time.time() - start

    best_acc = max(best_acc, acc)
    epoch_times.append(epoch_time)

    print(f"[TT] Epoch {epoch+1}/{EPOCHS} "
          f"Loss: {loss:.4f} | Acc: {acc:.4f} | "
          f"Time: {epoch_time:.1f}s")

avg_epoch_time = sum(epoch_times) / len(epoch_times)

# ---------------------------
# Metrics
# ---------------------------
num_params = sum(p.numel() for p in model.parameters())
model_path = f"results/swin_tt_rank{TT_RANK}.pth"
torch.save(model.state_dict(), model_path)
model_size_mb = os.path.getsize(model_path) / (1024 ** 2)

# Latency
dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
for _ in range(10):
    model(dummy)

start = time.time()
for _ in range(100):
    model(dummy)
latency = (time.time() - start) / 100

# ---------------------------
# Save Metrics
# ---------------------------
with open(f"results/tt_metrics_rank{TT_RANK}.txt", "w") as f:
    f.write("TT-Swin Metrics\n")
    f.write("----------------\n")
    f.write(f"TT Rank: {TT_RANK}\n")
    f.write(f"Best Val Accuracy: {best_acc:.4f}\n")
    f.write(f"Parameters: {num_params}\n")
    f.write(f"Model Size (MB): {model_size_mb:.2f}\n")
    f.write(f"Latency (ms): {latency * 1000:.2f}\n")
    f.write(f"Avg Epoch Time (s): {avg_epoch_time:.2f}\n")

print("\nTT-Swin metrics saved successfully.")
