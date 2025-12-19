import pandas as pd
import matplotlib.pyplot as plt

# Load results
df = pd.read_csv("results/tt_rank_ablation.csv")

# ---------------------------
# Plot 1: Accuracy vs TT Rank
# ---------------------------
plt.figure()
plt.plot(df["TT Rank"], df["Accuracy"], marker="o")
plt.xlabel("TT Rank")
plt.ylabel("Validation Accuracy")
plt.title("Accuracy vs TT Rank (TT-Swin)")
plt.grid(True)
plt.savefig("results/accuracy_vs_rank.png", dpi=300)
plt.close()

# ---------------------------
# Plot 2: Params vs Accuracy
# ---------------------------
plt.figure()
plt.scatter(df["Params (M)"], df["Accuracy"], s=60)
for i, r in enumerate(df["TT Rank"]):
    plt.annotate(f"R={r}", (df["Params (M)"][i], df["Accuracy"][i]))
plt.xlabel("Parameters (Millions)")
plt.ylabel("Validation Accuracy")
plt.title("Accuracy vs Model Size (TT-Swin)")
plt.grid(True)
plt.savefig("results/accuracy_vs_params.png", dpi=300)
plt.close()

# ---------------------------
# Plot 3: Model Size vs Accuracy
# ---------------------------
plt.figure()
plt.plot(df["Model Size (MB)"], df["Accuracy"], marker="s")
plt.xlabel("Model Size (MB)")
plt.ylabel("Validation Accuracy")
plt.title("Accuracy vs Model Disk Size")
plt.grid(True)
plt.savefig("results/accuracy_vs_model_size.png", dpi=300)
plt.close()

print("Plots saved in results/")
