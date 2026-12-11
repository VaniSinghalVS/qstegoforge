import json, numpy as np, matplotlib.pyplot as plt

with open("results/psnr_ssim.json") as f:
    data = json.load(f)

modes = ["classical_frequency", "classical_spatial", "quantum_spatial_statevector"]
mode_labels = ["Classical\nFrequency", "Classical\nSpatial", "Quantum Spatial\n(Statevector)"]
colors = ["#4C72B0", "#DD8452", "#55A868"]

psnr_data = {m: [] for m in modes}
for r in data:
    psnr_data[r["embedding_mode"]].append(r["psnr"])

fig, ax = plt.subplots(figsize=(8, 6))

bp = ax.boxplot(
    [psnr_data[m] for m in modes],
    labels=mode_labels,
    patch_artist=True,
    medianprops=dict(color="black", linewidth=2),
    whiskerprops=dict(linewidth=1.5),
    capprops=dict(linewidth=1.5),
    flierprops=dict(marker="o", markersize=4, linestyle="none")
)

for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

for i, m in enumerate(modes):
    vals = psnr_data[m]
    mean = np.mean(vals)
    ax.plot(i + 1, mean, marker="D", color="black", markersize=6, zorder=5, label="Mean" if i == 0 else "")
    ax.text(i + 1 + 0.18, mean + 0.3, f"{mean:.2f} dB", va="bottom", fontsize=9, fontweight="bold")
ax.axhline(y=42, color="red", linestyle="--", linewidth=1.2, label="42 dB visibility threshold")

ax.set_ylabel("PSNR (dB)", fontsize=12)
ax.set_title("QStegoForge: PSNR Distribution by Embedding Mode (n=50 per mode)", fontsize=13, fontweight="bold")
ax.set_ylim(40, 85)
ax.yaxis.grid(True, linestyle="--", alpha=0.7)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(fontsize=10)

plt.tight_layout()
plt.savefig("results/fig_psnr_distribution.png", dpi=300, bbox_inches="tight")
print("Saved: results/fig_psnr_distribution.png")
plt.show()