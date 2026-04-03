import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_class_distribution(counts_by_split: dict[str, dict[str, int]], output_path):
    rows = []
    for split_name, class_counts in counts_by_split.items():
        for class_name, count in class_counts.items():
            rows.append({"split": split_name, "class": class_name, "count": count})
    df = pd.DataFrame(rows)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="split", y="count", hue="class", palette="Set2")
    plt.title("Dataset Class Distribution")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_training_history(history: list[dict], output_path):
    history_df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(history_df["epoch"], history_df["train_accuracy"], label="Train Accuracy")
    axes[1].plot(history_df["epoch"], history_df["val_accuracy"], label="Validation Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(confusion_matrix, labels, output_path):
    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
