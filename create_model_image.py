"""Draw the actual BiLSTM architecture used in model.py -> model_architecture.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

LAYERS = [
    ("Input", "30 features\n(Time, V1-V28, Amount)\nshape (1, 30)", "#e8eef7"),
    ("Bidirectional LSTM", "64 units each way\nreturn_sequences=True", "#2a6fdb"),
    ("Dropout", "rate 0.3", "#c9d6ea"),
    ("Bidirectional LSTM", "32 units each way", "#2a6fdb"),
    ("Dropout", "rate 0.3", "#c9d6ea"),
    ("Dense", "16 units, ReLU", "#5b8def"),
    ("Output", "1 unit, sigmoid\nP(fraud)", "#d9534f"),
]


def main(path: str = "model_architecture.png") -> None:
    fig, ax = plt.subplots(figsize=(14, 3.6))
    ax.set_xlim(0, len(LAYERS) * 2)
    ax.set_ylim(0, 3)
    ax.axis("off")
    for i, (name, detail, color) in enumerate(LAYERS):
        x = i * 2 + 0.15
        dark = color in ("#2a6fdb", "#5b8def", "#d9534f")
        ax.add_patch(FancyBboxPatch((x, 0.6), 1.7, 1.8, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    facecolor=color, edgecolor="#333333", linewidth=1))
        ax.text(x + 0.85, 1.95, name, ha="center", va="center", fontsize=11, weight="bold",
                color="white" if dark else "#1b1b1b")
        ax.text(x + 0.85, 1.15, detail, ha="center", va="center", fontsize=8.5,
                color="white" if dark else "#1b1b1b")
        if i < len(LAYERS) - 1:
            ax.annotate("", xy=(x + 2.0, 1.5), xytext=(x + 1.75, 1.5),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    ax.set_title("BiLSTM fraud detection model  -  Adam optimizer, binary cross-entropy loss", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
