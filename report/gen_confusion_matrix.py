"""Generate per-class binary confusion matrices for RoBERTa E6 (threshold=0.8) with percentages."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.colors import LogNorm

# Blues starting at 0.15 (light blue) not 0.0 (white) — all 4 cells stay visible
_blues = mcolors.LinearSegmentedColormap.from_list(
    "blues_clipped", plt.cm.Blues(np.linspace(0.15, 1.0, 256))
)

TOTAL = 5427

DATA = {
    "admiration":     {"TN": 4673, "FP": 250,  "FN": 104, "TP": 400},
    "amusement":      {"TN": 5074, "FP": 89,   "FN": 15,  "TP": 249},
    "anger":          {"TN": 5083, "FP": 146,  "FN": 79,  "TP": 119},
    "annoyance":      {"TN": 4833, "FP": 274,  "FN": 183, "TP": 137},
    "approval":       {"TN": 4802, "FP": 274,  "FN": 179, "TP": 172},
    "caring":         {"TN": 5189, "FP": 103,  "FN": 79,  "TP": 56},
    "confusion":      {"TN": 5151, "FP": 123,  "FN": 72,  "TP": 81},
    "curiosity":      {"TN": 4919, "FP": 224,  "FN": 75,  "TP": 209},
    "desire":         {"TN": 5314, "FP": 30,   "FN": 41,  "TP": 42},
    "disappointment": {"TN": 5161, "FP": 115,  "FN": 97,  "TP": 54},
    "disapproval":    {"TN": 4958, "FP": 202,  "FN": 135, "TP": 132},
    "disgust":        {"TN": 5241, "FP": 63,   "FN": 63,  "TP": 60},
    "embarrassment":  {"TN": 5380, "FP": 10,   "FN": 22,  "TP": 15},
    "excitement":     {"TN": 5234, "FP": 90,   "FN": 58,  "TP": 45},
    "fear":           {"TN": 5301, "FP": 48,   "FN": 18,  "TP": 60},
    "gratitude":      {"TN": 5032, "FP": 43,   "FN": 30,  "TP": 322},
    "grief":          {"TN": 5420, "FP": 1,    "FN": 5,   "TP": 1},
    "joy":            {"TN": 5162, "FP": 104,  "FN": 49,  "TP": 112},
    "love":           {"TN": 5108, "FP": 81,   "FN": 26,  "TP": 212},
    "nervousness":    {"TN": 5395, "FP": 9,    "FN": 14,  "TP": 9},
    "optimism":       {"TN": 5152, "FP": 89,   "FN": 70,  "TP": 116},
    "pride":          {"TN": 5408, "FP": 3,    "FN": 10,  "TP": 6},
    "realization":    {"TN": 5196, "FP": 86,   "FN": 113, "TP": 32},
    "relief":         {"TN": 5413, "FP": 3,    "FN": 7,   "TP": 4},
    "remorse":        {"TN": 5337, "FP": 34,   "FN": 6,   "TP": 50},
    "sadness":        {"TN": 5174, "FP": 97,   "FN": 54,  "TP": 102},
    "surprise":       {"TN": 5203, "FP": 83,   "FN": 57,  "TP": 84},
    "neutral":        {"TN": 3407, "FP": 233,  "FN": 1006,"TP": 781},
}

emotions = list(DATA.keys())
n_cols = 4
n_rows = 7  # 28 / 4

fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 22))
fig.suptitle("Per-Class Confusion Matrices — RoBERTa (E6, threshold=0.8)\n(cell values = % of total test samples)",
             fontsize=13, fontweight="bold", y=0.995)

for idx, emotion in enumerate(emotions):
    row, col = divmod(idx, n_cols)
    ax = axes[row][col]
    d = DATA[emotion]

    # Build 2×2 matrix: rows=True label (Neg/Pos), cols=Pred (Neg/Pos)
    # [[TN, FP], [FN, TP]]
    cm = np.array([[d["TN"], d["FP"]], [d["FN"], d["TP"]]], dtype=float)
    cm_pct = cm / TOTAL * 100

    # Log scale per block: spreads apart small values (e.g. 1.9%, 4.6%, 7.4%)
    # that would collapse to the same shade under linear scaling
    vmin = max(cm_pct.min(), 0.01)  # guard against zero
    norm = LogNorm(vmin=vmin, vmax=cm_pct.max())
    im = ax.imshow(cm_pct, cmap=_blues, norm=norm)

    # Text is white when value is in the top half of the log range
    log_mid = (np.log(vmin) + np.log(cm_pct.max())) / 2
    threshold = np.exp(log_mid)
    for r in range(2):
        for c in range(2):
            val = cm_pct[r, c]
            color = "white" if val > threshold else "black"
            ax.text(c, r, f"{val:.1f}%", ha="center", va="center",
                    fontsize=7.5, color=color, fontweight="bold")

    ax.set_title(emotion, fontsize=8.5, fontweight="bold", pad=3)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Neg", "Pos"], fontsize=7)
    ax.set_yticklabels(["Neg", "Pos"], fontsize=7)
    ax.set_xlabel("Predicted", fontsize=7, labelpad=1)
    ax.set_ylabel("True", fontsize=7, labelpad=1)

fig.tight_layout(rect=[0, 0, 1, 0.993])

out_path = "figs/confusion_matrix_roberta.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved to {out_path}")
