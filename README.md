# Quantum-Inspired Tensor Network Compression of Swin Transformer

## Overview
This project explores **quantum-inspired tensor network methods** to compress and optimize Vision Transformer models for **aerospace vision tasks**.

We apply **Tensor Train (TT) decomposition** to the MLP layers of a **Swin Transformer**, significantly reducing model size and parameters while preserving most of the original classification performance. The motivation is efficient **onboard inference**, where memory and compute resources are limited.

---

## Motivation
Modern Vision Transformers achieve strong accuracy but are often too large for deployment in aerospace systems such as satellites, UAVs, and airborne platforms.

Tensor Networks, originally developed in quantum physics, provide structured low-rank representations that enable:
- Parameter reduction
- Implicit regularization
- Improved efficiency under tight resource constraints

---

## Baseline Model
- Architecture: Swin Transformer (Tiny)
- Dataset: EuroSAT (remote sensing imagery)
- Parameters: ~27.5M
- Model size: ~105 MB

---

## Quantum-Inspired Compression Method
- Dense linear layers in Swin MLP blocks are replaced with **Tensor Train (TT) linear layers**
- TT compression is controlled via a single hyperparameter: **TT rank**
- Lower TT ranks enforce stronger compression and regularization

---

## TT Rank Ablation Study
A systematic ablation study was conducted to analyze the effect of TT rank on performance and efficiency.

**TT ranks evaluated:**  
2, 4, 8, 16, 32


For each rank:
- The model was fine-tuned
- Validation accuracy was measured
- Parameter count, model size, and inference latency were benchmarked

---

## Results Summary

| TT Rank | Accuracy | Params (M) | Model Size (MB) | Latency (ms) |
|--------|----------|------------|-----------------|--------------|
| 2  | 0.925 | 10.28 | 39.3 | 28.4 |
| 4  | 0.928 | 10.30 | 39.4 | 27.2 |
| 8  | 0.909 | 10.37 | 39.7 | 27.1 |
| 16 | 0.913 | 10.63 | 40.7 | 27.2 |
| 32 | 0.899 | 11.46 | 43.8 | 29.7 |

**Key observation:**  
Moderate TT ranks (2–4) provide the best trade-off between compression and accuracy. Increasing TT rank does not monotonically improve performance, highlighting the importance of rank-aware tensor network design.

---

## Project Structure
swin-tn-aerospace/
├── models/
│ ├── tt_linear.py # Tensor Train linear layer
│ └── swin_tt.py # Swin Transformer with TT layers
├── train_baseline.py # Baseline Swin training
├── train_tt.py # TT-Swin fine-tuning
├── eval_tt.py # Evaluation and benchmarking
├── ablation_tt.py # TT rank ablation study
├── plot_ablation.py # Visualization scripts
└── results/
└── tt_rank_ablation.csv


---

## Technologies Used
- Python
- PyTorch
- Vision Transformers (Swin)
- Tensor Networks (Tensor Train)
- TensorLy
- timm
- CUDA

---

## Aerospace Relevance
This work demonstrates how **quantum-inspired tensor network techniques** can be applied to reduce the computational footprint of deep vision models, enabling deployment in **resource-constrained aerospace systems** such as satellites, UAVs, and airborne perception platforms.

---

## Author
**Tank Chirag**  
M.Sc. Artificial Intelligence Engineering of Autonomous Systems
