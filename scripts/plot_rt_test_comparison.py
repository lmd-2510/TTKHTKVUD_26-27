"""Build the report figures from paired, held-out EEG-Inception predictions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/metrics/selected_test"
FIGURES = ROOT / "docs/report/latex/figures"


def load_run(folder):
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(folder / "predictions.csv", float_precision="round_trip")
    rows = rows.set_index(["subject", "raw_event_sample"]).sort_index()
    if not rows.index.is_unique:
        raise ValueError(f"Duplicate test trials in {folder}")
    threshold = report["selected_config"]["threshold"]
    scores = rows.target_probability.to_numpy()
    assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
    predicted = scores > threshold
    np.testing.assert_array_equal(rows.predicted_label, predicted)
    cm = confusion_matrix(rows.true_label, predicted, labels=[0, 1])
    np.testing.assert_array_equal(cm, report["confusion_matrix"])
    return rows, threshold, cm


def main():
    original = load_run(RESULTS / "original")
    combined = load_run(RESULTS)
    pd.testing.assert_series_equal(original[0].true_label, combined[0].true_label)
    y = original[0].true_label
    runs = [("Original", "#19567b", original), ("B+C", "#b94f25", combined)]
    fig, ax = plt.subplots(figsize=(7.3, 4.4), layout="constrained")
    for name, color, (rows, threshold, cm) in runs:
        scores = rows.target_probability
        precision, recall, _ = precision_recall_curve(y, scores)
        ap = average_precision_score(y, scores)
        ax.step(recall, precision, where="post", color=color, linewidth=1.5,
                label=f"{name}   AP {ap:.3f}")
        for cutoff, marker in [(0.5, "o"), (threshold, "D")]:
            tn, fp, fn, tp = confusion_matrix(y, scores > cutoff, labels=[0, 1]).ravel()
            ax.scatter(tp / (tp + fn), tp / (tp + fp), marker=marker, color=color,
                       s=58, edgecolors="white", linewidth=0.9, zorder=4)
        print(f"{name}: AP={ap:.6f}, threshold={threshold:.6f}, matrix={cm.tolist()}")
    ax.axhline(y.mean(), color="0.45", ls="--", lw=1, label=f"Target prevalence   {y.mean():.1%}")
    lines, labels = ax.get_legend_handles_labels()
    for marker, label in [("o", "Default threshold"), ("D", "Validation-selected threshold")]:
        lines.append(Line2D([], [], marker=marker, color="0.25", ls="none"))
        labels.append(label)
    ax.legend(lines, labels, loc="lower left", bbox_to_anchor=(0.02, 0.19), fontsize=9)
    ax.set(xlim=(-0.01, 1.01), ylim=(0, 1.025), xlabel="Target recall", ylabel="Target precision")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.16)
    fig.savefig(FIGURES / "rt_test_precision_recall.png", dpi=240)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), layout="constrained")
    for ax, (name, color, (_, threshold, cm)) in zip(axes, runs):
        rates = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{name}   ·   threshold {threshold:.3f}", color=color, fontsize=12)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Standard", "Target"],
               yticklabels=["Standard", "Target"], xlabel="Predicted class")
        for i, j in np.ndindex(2, 2):
            ax.text(j, i, f"{cm[i, j]:,}\n{rates[i, j]:.1%}", ha="center", va="center",
                    color="white" if rates[i, j] > 0.53 else "#163b53", fontsize=13)
    axes[0].set_ylabel("True class")
    fig.savefig(FIGURES / "rt_test_confusion_pair.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
