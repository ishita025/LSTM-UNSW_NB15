# comparison.py

import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve
)

# ==============================
# Create graphs folder
# ==============================
graph_dir = "graphs"
os.makedirs(graph_dir, exist_ok=True)

output_dir = "output_files"

# ==============================
# Load Centralized Data
# ==============================
with open(os.path.join(output_dir, "centralized_history.pkl"), "rb") as f:
    centralized_history = pickle.load(f)

y_true_central = np.load(os.path.join(output_dir, "y_test_true_central.npy"))
y_pred_central = np.load(os.path.join(output_dir, "y_test_pred_central.npy"))

# ==============================
# Load Federated Data
# ==============================
with open(os.path.join(output_dir, "federated_history.pkl"), "rb") as f:
    federated_history = pickle.load(f)

y_true_fed = np.load(os.path.join(output_dir, "y_val_true_final.npy"))
y_pred_fed = np.load(os.path.join(output_dir, "y_val_pred_final.npy"))

# ==============================
# Compute Metrics
# ==============================
def compute_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "cm": cm,
        "TPR": tp / (tp + fn),  # sensitivity / recall
        "TNR": tn / (tn + fp),  # specificity
        "FPR": fp / (fp + tn),
        "FNR": fn / (fn + tp),
    }

central_metrics = compute_metrics(y_true_central, y_pred_central)
fed_metrics = compute_metrics(y_true_fed, y_pred_fed)

# ==============================
# Print Summary Table
# ==============================
print("\n📊 Model Comparison Summary:\n")
print(f"{'Metric':<12} | {'Centralized':<12} | {'Federated':<12}")
print("-" * 40)
for key in ["accuracy", "precision", "recall", "f1", "TPR", "TNR", "FPR", "FNR"]:
    print(f"{key:<12} | {central_metrics[key]:<12.4f} | {fed_metrics[key]:<12.4f}")

# ==============================
# Plot Helpers
# ==============================
def annotate_points(x, y):
    for i, j in zip(x, y):
        plt.text(i, j, f"{j:.3f}", ha="center", va="bottom", fontsize=8)

# ==============================
# Accuracy Curves
# ==============================
plt.figure(figsize=(8,5))
plt.plot(centralized_history['accuracy'], label="Centralized Train")
plt.plot(centralized_history['val_accuracy'], label="Centralized Val")
annotate_points(range(len(centralized_history['accuracy'])), centralized_history['accuracy'])
plt.title("Centralized Accuracy")
plt.xlabel("Epochs"); plt.ylabel("Accuracy"); plt.legend()
plt.savefig(os.path.join(graph_dir, "centralized_accuracy.png"))
plt.close()

plt.figure(figsize=(8,5))
plt.plot([m["accuracy"] for m in federated_history], marker='o', label="Federated Accuracy")
annotate_points(range(1, len(federated_history)+1), [m["accuracy"] for m in federated_history])
plt.title("Federated Accuracy per Round")
plt.xlabel("Round"); plt.ylabel("Accuracy"); plt.legend()
plt.savefig(os.path.join(graph_dir, "federated_accuracy.png"))
plt.close()

plt.figure(figsize=(8,5))
plt.bar(["Centralized", "Federated"], [central_metrics["accuracy"], fed_metrics["accuracy"]], color=["blue","green"])
annotate_points([0,1], [central_metrics["accuracy"], fed_metrics["accuracy"]])
plt.title("Comparison of Accuracy")
plt.ylabel("Accuracy")
plt.savefig(os.path.join(graph_dir, "comparison_accuracy.png"))
plt.close()

# ==============================
# Precision, Recall, F1
# ==============================
def plot_prf(metrics, name):
    values = [metrics["precision"], metrics["recall"], metrics["f1"]]
    labels = ["Precision", "Recall", "F1"]
    plt.figure(figsize=(6,4))
    bars = plt.bar(labels, values, color="skyblue")
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, val, f"{val:.3f}", ha="center", va="bottom")
    plt.title(f"{name} Precision, Recall, F1")
    plt.ylim(0,1)
    plt.savefig(os.path.join(graph_dir, f"{name.lower()}_prf.png"))
    plt.close()

plot_prf(central_metrics, "Centralized")
plot_prf(fed_metrics, "Federated")

plt.figure(figsize=(6,4))
labels = ["Precision", "Recall", "F1"]
central_vals = [central_metrics["precision"], central_metrics["recall"], central_metrics["f1"]]
fed_vals = [fed_metrics["precision"], fed_metrics["recall"], fed_metrics["f1"]]

x = np.arange(len(labels))
width = 0.35
plt.bar(x - width/2, central_vals, width, label="Centralized")
plt.bar(x + width/2, fed_vals, width, label="Federated")
for i, v in enumerate(central_vals):
    plt.text(i - width/2, v, f"{v:.3f}", ha="center", va="bottom")
for i, v in enumerate(fed_vals):
    plt.text(i + width/2, v, f"{v:.3f}", ha="center", va="bottom")
plt.xticks(x, labels)
plt.title("Comparison of Precision, Recall, F1")
plt.ylim(0,1)
plt.legend()
plt.savefig(os.path.join(graph_dir, "comparison_prf.png"))
plt.close()

# ==============================
# Confusion Matrices
# ==============================
def plot_cm(cm, name):
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.savefig(os.path.join(graph_dir, f"{name.lower()}_confusion_matrix.png"))
    plt.close()

plot_cm(central_metrics["cm"], "Centralized")
plot_cm(fed_metrics["cm"], "Federated")

# ==============================
# TPR, TNR, FPR, FNR
# ==============================
def plot_rates(metrics, name):
    values = [metrics["TPR"], metrics["TNR"], metrics["FPR"], metrics["FNR"]]
    labels = ["TPR", "TNR", "FPR", "FNR"]
    plt.figure(figsize=(6,4))
    bars = plt.bar(labels, values, color="orange")
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, val, f"{val:.3f}", ha="center", va="bottom")
    plt.title(f"{name} Rates")
    plt.ylim(0,1)
    plt.savefig(os.path.join(graph_dir, f"{name.lower()}_rates.png"))
    plt.close()

plot_rates(central_metrics, "Centralized")
plot_rates(fed_metrics, "Federated")

# ==============================
# ROC Curves
# ==============================
def plot_roc(y_true, y_pred, name):
    fpr, tpr, _ = roc_curve(y_true, y_pred, pos_label=max(y_true))
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1], [0,1], "k--")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"{name} ROC Curve")
    plt.legend()
    plt.savefig(os.path.join(graph_dir, f"{name.lower()}_roc.png"))
    plt.close()

plot_roc(y_true_central, y_pred_central, "Centralized")
plot_roc(y_true_fed, y_pred_fed, "Federated")

# ==============================
# Precision-Recall Curves
# ==============================
def plot_pr(y_true, y_pred, name):
    precision, recall, _ = precision_recall_curve(y_true, y_pred, pos_label=max(y_true))
    plt.figure(figsize=(6,5))
    plt.plot(recall, precision)
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"{name} Precision-Recall Curve")
    plt.savefig(os.path.join(graph_dir, f"{name.lower()}_pr_curve.png"))
    plt.close()

plot_pr(y_true_central, y_pred_central, "Centralized")
plot_pr(y_true_fed, y_pred_fed, "Federated")

print(f"\n✅ All graphs saved in: {os.path.abspath(graph_dir)}")
