import torch
import os
import time
from models.swin_tt import create_swin_tt

# ---------------------------
# Config
# ---------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
NUM_CLASSES = 10
TT_RANK = 8
MODEL_PATH = f"results/swin_tt_rank{TT_RANK}.pth"

# ---------------------------
# Load Model
# ---------------------------
model = create_swin_tt(
    num_classes=NUM_CLASSES,
    tt_rank=TT_RANK,
    pretrained=False
).to(DEVICE)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ---------------------------
# Parameter Count
# ---------------------------
num_params = sum(p.numel() for p in model.parameters())
print(f"TT Params: {num_params / 1e6:.2f} M")

# ---------------------------
# Model Size
# ---------------------------
model_size_mb = os.path.getsize(MODEL_PATH) / (1024 ** 2)
print(f"TT Model Size: {model_size_mb:.2f} MB")

# ---------------------------
# Latency Benchmark
# ---------------------------
dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)

# Warm-up
for _ in range(20):
    model(dummy)

start = time.time()
for _ in range(100):
    model(dummy)
latency = (time.time() - start) / 100

print(f"TT Inference Latency: {latency * 1000:.2f} ms")
