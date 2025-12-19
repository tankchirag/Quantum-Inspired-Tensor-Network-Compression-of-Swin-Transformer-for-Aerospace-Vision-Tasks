import torch
import torch.nn as nn
import time
import os
import csv
import random
import numpy as np
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from models.swin_tt import create_swin_tt
from tqdm import tqdm

# ---------------------------
# Reproducibility
# ---------------------------
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ---------------------------
# Config
# ---------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
EPOCHS = 3
LR = 3e-4
NUM_CLASSES = 10
IMG_SIZE = 224
TT_RANKS = [2, 4, 8, 16, 32]

os.makedirs("results", exist_ok=True)

# ---------------------------
# Dataset (load ONCE)
# ---------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

dataset = datasets.EuroSAT(
    root="./data",
    download=False,
    transform=transform
)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,      # 🔑 WINDOWS FIX
    pin_memory=True
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,      # 🔑 WINDOWS FIX
    pin_memory=True
)

# ---------------------------
# Utils
# ---------------------------
def evaluate(model):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total

def benchmark_latency(model):
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)

    for _ in range(20):
        model(dummy)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        model(dummy)
    torch.cuda.synchronize()

    return (time.time() - start) / 100

# ---------------------------
# Ablation Loop
# ---------------------------
results = []

for rank in TT_RANKS:
    print(f"\n===== TT Rank {rank} =====")

    model = create_swin_tt(
        num_classes=NUM_CLASSES,
        tt_rank=rank,
        pretrained=True
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    # ---- Fine-tuning ----
    for epoch in range(EPOCHS):
        model.train()
        for x, y in tqdm(train_loader, leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    # ---- Metrics ----
    acc = evaluate(model)
    params = sum(p.numel() for p in model.parameters())
    latency = benchmark_latency(model)

    model_path = f"results/swin_tt_rank{rank}.pth"
    torch.save(model.state_dict(), model_path)
    size_mb = os.path.getsize(model_path) / (1024 ** 2)

    results.append([
        rank,
        acc,
        params / 1e6,
        size_mb,
        latency * 1000
    ])

# ---------------------------
# Save CSV
# ---------------------------
csv_path = "results/tt_rank_ablation.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["TT Rank", "Accuracy", "Params (M)", "Model Size (MB)", "Latency (ms)"])
    writer.writerows(results)

print("\nTT Rank Ablation Study Completed")
print(f"Results saved to: {csv_path}")
