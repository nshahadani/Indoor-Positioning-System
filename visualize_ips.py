import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

# ─────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────
fp  = pd.read_csv("ips_fingerprint_map.csv")
res = pd.read_csv("knn_results.csv")

print("✅ Data loaded")
print(f"   Fingerprint map : {fp.shape}")
print(f"   KNN results     : {res.shape}")


# ─────────────────────────────────────────
# 2. PIVOT FINGERPRINT MAP
# ─────────────────────────────────────────
pivot = fp.pivot_table(
    index="pos_y",
    columns="pos_x",
    values="mean_rssi",
    aggfunc="mean"
)

ap_list = sorted(fp["ap_name"].unique())


# ─────────────────────────────────────────
# 3. SETUP FIGURE — 2 rows x 3 cols
#    Row 1: heatmap per AP (4 APs)
#    Row 2: avg heatmap + predicted vs actual
# ─────────────────────────────────────────
fig = plt.figure(figsize=(20, 12))
fig.patch.set_facecolor("#0f0f1a")
fig.suptitle(
    "Indoor Positioning System — RSSI Heatmaps & KNN Positioning",
    fontsize=16, fontweight="bold", color="white", y=0.98
)

# Custom color map: deep blue (weak) → green → yellow (strong)
cmap = LinearSegmentedColormap.from_list(
    "rssi", ["#0d0221", "#1b4f72", "#117a65", "#d4ac0d", "#e74c3c"]
)


# ─────────────────────────────────────────
# 4. HEATMAP PER AP  (top row — 4 subplots)
# ─────────────────────────────────────────
for i, ap in enumerate(ap_list):
    ax = fig.add_subplot(2, 3, i + 1)

    ap_data = fp[fp["ap_name"] == ap].pivot_table(
        index="pos_y", columns="pos_x", values="mean_rssi"
    )

    im = ax.imshow(
        ap_data.values,
        cmap=cmap,
        aspect="auto",
        origin="lower",
        vmin=-100, vmax=-20,
        extent=[
            ap_data.columns.min(), ap_data.columns.max(),
            ap_data.index.min(),   ap_data.index.max()
        ]
    )

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("RSSI (dBm)", color="white", fontsize=8)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # Mark AP position
    ap_pos = {
        "AP_1": (0, 0), "AP_2": (10, 0),
        "AP_3": (0, 8), "AP_4": (10, 8)
    }
    if ap in ap_pos:
        ax.plot(*ap_pos[ap], marker="^", color="#f39c12",
                markersize=12, zorder=5, label="AP position")
        ax.annotate(ap, xy=ap_pos[ap],
                    xytext=(ap_pos[ap][0] + 0.3, ap_pos[ap][1] + 0.3),
                    color="#f39c12", fontsize=8, fontweight="bold")

    ax.set_title(f"Signal Strength — {ap}", color="white",
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("X (meters)", color="white", fontsize=8)
    ax.set_ylabel("Y (meters)", color="white", fontsize=8)
    ax.tick_params(colors="white")
    ax.set_facecolor("#0f0f1a")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")


# ─────────────────────────────────────────
# 5. AVERAGE RSSI HEATMAP  (bottom left)
# ─────────────────────────────────────────
ax5 = fig.add_subplot(2, 3, 5)

avg_pivot = fp.pivot_table(
    index="pos_y", columns="pos_x", values="mean_rssi", aggfunc="mean"
)

im5 = ax5.imshow(
    avg_pivot.values,
    cmap=cmap,
    aspect="auto",
    origin="lower",
    vmin=-100, vmax=-20,
    extent=[
        avg_pivot.columns.min(), avg_pivot.columns.max(),
        avg_pivot.index.min(),   avg_pivot.index.max()
    ]
)

cbar5 = plt.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)
cbar5.set_label("Avg RSSI (dBm)", color="white", fontsize=8)
cbar5.ax.yaxis.set_tick_params(color="white")
plt.setp(cbar5.ax.yaxis.get_ticklabels(), color="white")

# Plot all 4 AP positions
for ap, (ax_x, ax_y) in {
    "AP_1": (0, 0), "AP_2": (10, 0),
    "AP_3": (0, 8), "AP_4": (10, 8)
}.items():
    ax5.plot(ax_x, ax_y, marker="^", color="#f39c12",
             markersize=12, zorder=5)
    ax5.annotate(ap, xy=(ax_x, ax_y),
                 xytext=(ax_x + 0.3, ax_y + 0.3),
                 color="#f39c12", fontsize=8, fontweight="bold")

ax5.set_title("Average Signal Strength (All APs)", color="white",
              fontsize=10, fontweight="bold")
ax5.set_xlabel("X (meters)", color="white", fontsize=8)
ax5.set_ylabel("Y (meters)", color="white", fontsize=8)
ax5.tick_params(colors="white")
ax5.set_facecolor("#0f0f1a")
for spine in ax5.spines.values():
    spine.set_edgecolor("#333355")


# ─────────────────────────────────────────
# 6. PREDICTED vs ACTUAL  (bottom right)
# ─────────────────────────────────────────
ax6 = fig.add_subplot(2, 3, 6)
ax6.set_facecolor("#0f0f1a")
for spine in ax6.spines.values():
    spine.set_edgecolor("#333355")

# Draw room boundary
room_rect = plt.Rectangle((0, 0), 10, 8,
                           linewidth=2, edgecolor="#444466",
                           facecolor="#12122a")
ax6.add_patch(room_rect)

# Draw grid lines
for gx in range(0, 11):
    ax6.axvline(gx, color="#1a1a2e", linewidth=0.5)
for gy in range(0, 9):
    ax6.axhline(gy, color="#1a1a2e", linewidth=0.5)

# Draw error lines between actual and predicted
for _, row in res.iterrows():
    ax6.plot(
        [row["actual_x"], row["predicted_x"]],
        [row["actual_y"], row["predicted_y"]],
        color="#e74c3c", linewidth=0.8, alpha=0.5
    )

# Plot actual positions
ax6.scatter(
    res["actual_x"], res["actual_y"],
    c="#3498db", s=80, zorder=4,
    label="Actual position", edgecolors="white", linewidths=0.5
)

# Plot predicted positions
ax6.scatter(
    res["predicted_x"], res["predicted_y"],
    c="#2ecc71", s=80, zorder=4, marker="x",
    label="Predicted position", linewidths=1.5
)

# AP markers
for ap, (ax_x, ax_y) in {
    "AP_1": (0, 0), "AP_2": (10, 0),
    "AP_3": (0, 8), "AP_4": (10, 8)
}.items():
    ax6.plot(ax_x, ax_y, marker="^", color="#f39c12",
             markersize=12, zorder=5)
    ax6.annotate(ap, xy=(ax_x, ax_y),
                 xytext=(ax_x + 0.2, ax_y + 0.2),
                 color="#f39c12", fontsize=8, fontweight="bold")

# Mean error annotation
mean_err = res["error_m"].mean()
ax6.text(
    0.5, 0.04,
    f"Mean Error: {mean_err:.3f} m",
    transform=ax6.transAxes,
    ha="center", fontsize=9, fontweight="bold",
    color="white",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a1a40",
              edgecolor="#3498db", alpha=0.9)
)

ax6.set_xlim(-0.5, 10.5)
ax6.set_ylim(-0.5, 8.5)
ax6.set_title("KNN: Predicted vs Actual Positions", color="white",
              fontsize=10, fontweight="bold")
ax6.set_xlabel("X (meters)", color="white", fontsize=8)
ax6.set_ylabel("Y (meters)", color="white", fontsize=8)
ax6.tick_params(colors="white")
ax6.legend(loc="upper center",
           facecolor="#1a1a40", edgecolor="#444466",
           labelcolor="white", fontsize=8)


# ─────────────────────────────────────────
# 7. SAVE & SHOW
# ─────────────────────────────────────────
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("ips_visualization.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
print("✅ Visualization saved as: ips_visualization.png")
plt.show()