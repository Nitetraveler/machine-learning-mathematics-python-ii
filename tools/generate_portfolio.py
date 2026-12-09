"""Evidence-driven engineering portfolio.
Author: Tariq Hussain
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import FEATURES, REG_FEATURES, Standardizer, add_bias, sigmoid
from sklearn.metrics import roc_curve
import linreg
import pca
import gaussian

OUT = ROOT / "portfolio"
OUT.mkdir(exist_ok=True)

AUTHOR = "Tariq Hussain"
NAVY = "#10243a"
TEAL = "#087f8c"
BLUE = "#2563eb"
GOLD = "#d97706"
GREEN = "#15803d"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.labelcolor": NAVY,
    "text.color": NAVY,
    "figure.facecolor": "white",
})

def read(name):
    return json.loads(
        (ROOT / "reports" / f"{name}.json").read_text()
    )

tr = pd.read_csv(ROOT / "data/train.csv")
va = pd.read_csv(ROOT / "data/val.csv")
te = pd.read_csv(ROOT / "data/test.csv")
batch = pd.read_csv(ROOT / "data/new_batch.csv")

lr = read("linreg")
log = read("logreg")
met = read("metrics")
pc = read("pca")
ga = read("gaussian")
nn = read("mlp")
inc = read("incident_report")
nw = read("newton")

manifest = []

def save(name, title, draw):
    fig, ax = plt.subplots(figsize=(12, 7))

    draw(ax)

    ax.set_title(title, fontsize=19, loc="left", pad=18)
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)

    fig.text(
        0.06, 0.96,
        "NIMBUSOPS | AIOPS ENGINEERING PORTFOLIO",
        fontsize=10, weight="bold", color=TEAL
    )

    fig.text(
        0.06, 0.025,
        f"Author: {AUTHOR} | Mathematics & Python II",
        fontsize=10, color=NAVY
    )

    fig.text(
        0.94, 0.025,
        f"{len(manifest)+1:02d} / 30",
        ha="right", fontsize=10, color=TEAL
    )

    fig.tight_layout(rect=[0.04, 0.07, 0.97, 0.93])

    path = OUT / f"{len(manifest)+1:02d}_{name}.png"

    fig.savefig(path, dpi=180)
    plt.close(fig)

    with Image.open(path) as im:
        im.verify()

    manifest.append(path.name)

    print(f"PASS: {path.name}", flush=True)

def bars(name, title, labels, values, ylabel, color=TEAL):
    def draw(ax):
        ax.bar(labels, values, color=color)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=20)
    save(name, title, draw)

def line(name, title, x, y, xlabel, ylabel, logy=False):
    def draw(ax):
        ax.plot(x, y, marker="o", color=BLUE, lw=2.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
    save(name, title, draw)

def heatmap(name, title, values, labels, fmt=".2f"):
    def draw(ax):
        im = ax.imshow(values, cmap="Blues")
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        ax.set_yticks(range(len(labels)), labels)

        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                ax.text(
                    j, i, format(values[i, j], fmt),
                    ha="center", va="center",
                    color="white" if values[i, j] > values.max()*0.65 else NAVY
                )

        ax.figure.colorbar(im, ax=ax, shrink=0.8)
    save(name, title, draw)


# 01: Dataset split
bars(
    "dataset_split", "Reproducible telemetry dataset",
    ["Training", "Validation", "Test"],
    [len(tr), len(va), len(te)], "Records"
)

# 02: Incident distribution
counts = tr.category_name.value_counts()
bars(
    "incident_distribution", "Training incident distribution",
    counts.index.tolist(), counts.values, "Records"
)

# 03: Incident rates
bars(
    "incident_rates", "Incident prevalence across splits",
    ["Training", "Validation", "Test", "Unseen batch"],
    [100*d.incident.mean() for d in (tr, va, te, batch)],
    "Incident rate (%)"
)

# 04: Correlation matrix
heatmap(
    "normal_correlation", "Normal telemetry correlation structure",
    tr.loc[tr.category == 0, FEATURES].corr().to_numpy(),
    FEATURES
)

# 05: CPU versus request rate
def cpu_scatter(ax):
    for name, group in tr.groupby("category_name"):
        ax.scatter(
            group.req_rate, group.cpu_util,
            s=12, alpha=0.45, label=name
        )
    ax.set_xlabel("Request rate")
    ax.set_ylabel("CPU utilisation (%)")
    ax.legend(fontsize=9)
save("cpu_request_relationship", "CPU and request-rate relationships", cpu_scatter)

# 06: Latency distributions
def latency_hist(ax):
    for name, group in tr.groupby("category_name"):
        ax.hist(
            group.p95_latency_ms,
            bins=35, alpha=0.45,
            density=True, label=name
        )
    ax.set_xlabel("p95 latency (ms)")
    ax.set_ylabel("Probability density")
    ax.legend(fontsize=9)
save("latency_distribution", "Latency behaviour by incident category", latency_hist)

# 07: Recovered coefficients
def coefficients(ax):
    x = np.arange(len(REG_FEATURES))
    ax.bar(x-0.2, [linreg.TRUE_COEF[k] for k in REG_FEATURES], 0.4, label="True")
    ax.bar(x+0.2, [lr["coef_raw"][k] for k in REG_FEATURES], 0.4, label="Estimated")
    ax.set_xticks(x, REG_FEATURES, rotation=25, ha="right")
    ax.set_ylabel("Regression coefficient")
    ax.legend()
save("regression_coefficients", "Recovery of mathematical ground truth", coefficients)

# 08: Ridge shrinkage
line(
    "ridge_shrinkage", "Ridge regularisation shrinks coefficients",
    [str(x) for x in lr["ridge_lambdas"]], lr["ridge_norms"],
    "Regularisation lambda", "Coefficient L2 norm"
)

# 09: Ridge validation error
line(
    "ridge_validation", "Validation error along the ridge path",
    [str(x) for x in lr["ridge_lambdas"]], lr["ridge_val_mse"],
    "Regularisation lambda", "Validation MSE"
)

# 10: Conditioning
X = tr[REG_FEATURES].to_numpy(float)
raw_cond = np.linalg.cond(add_bias(X).T @ add_bias(X))
Z = add_bias(Standardizer().fit_transform(X))
scaled_cond = np.linalg.cond(Z.T @ Z)

def conditioning(ax):
    ax.bar(["Raw features", "Standardised"], [raw_cond, scaled_cond], color=[GOLD, GREEN])
    ax.set_yscale("log")
    ax.set_ylabel("Condition number (log scale)")
save("conditioning", "Standardisation improves numerical conditioning", conditioning)

# 11: Gradient descent convergence
rawlog = (ROOT / "evidence/task2-regression.log").read_text()
history = re.findall(r"iter\s+(\d+)\s+train mse=([\d.eE+-]+)", rawlog)
assert history

line(
    "regression_convergence", "Stable gradient descent convergence",
    [int(x) for x,y in history], [float(y) for x,y in history],
    "Iteration", "Training MSE", True
)

# 12: Logistic model weights
lm = np.load(ROOT / "models/logreg.npz")
bars(
    "logistic_weights", "Regularised logistic regression parameters",
    ["Bias"] + FEATURES, lm["w"], "Weight"
)

# 13: Binary confusion matrix
policy = met["policies"]["default 0.5"]
heatmap(
    "logistic_confusion", "Incident classifier confusion matrix",
    np.array([[policy["tn"], policy["fp"]],
              [policy["fn"], policy["tp"]]]),
    ["Normal", "Incident"], "d"
)

# 14: Threshold performance
def threshold_performance(ax):
    labels = list(met["policies"])
    x = np.arange(len(labels))
    for j, key in enumerate(["precision", "recall", "f1"]):
        ax.bar(
            x+(j-1)*0.25,
            [met["policies"][k][key] for k in labels],
            0.25, label=key
        )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.1)
    ax.legend()
save("threshold_performance", "Operational decision threshold trade-offs", threshold_performance)

# 15: Operational cost
bars(
    "alert_cost", "Cost-sensitive incident detection",
    list(met["policies"]),
    [v["cost"] for v in met["policies"].values()],
    "Expected cost per window"
)

# 16: Cross-validation loss
line(
    "cross_validation_loss", "Five-fold regularisation selection",
    list(met["cv"]),
    [v["val_logloss_mean"] for v in met["cv"].values()],
    "Regularisation lambda", "Mean validation log-loss"
)

# 17: Cross-validation AUC
line(
    "cross_validation_auc", "Cross-validation discrimination performance",
    list(met["cv"]),
    [v["val_auc_mean"] for v in met["cv"].values()],
    "Regularisation lambda", "Mean ROC AUC"
)

# 18: ROC comparison
pm = np.load(ROOT / "models/pca.npz")
gm = np.load(ROOT / "models/gauss.npz")

Xt = te[FEATURES].to_numpy(float)
y = te.incident.to_numpy(int)

p_log = sigmoid(add_bias((Xt-lm["mean"])/lm["std"]) @ lm["w"])

p_pca = pca.reconstruction_error(
    (Xt-pm["mean"])/pm["std"],
    pm["mu"], pm["Vt"], int(pm["k"])
)

det = gaussian.GaussianDetector()
det.mu_, det.L_ = gm["mu"], gm["L"]
p_gauss = det.mahalanobis_sq((Xt-gm["mean"])/gm["std"])

def roc_comparison(ax):
    for name, scores, auc in [
        ("Logistic", p_log, met["test_auc"]),
        ("PCA", p_pca, pc["test_auc"]),
        ("Gaussian", p_gauss, ga["test_auc"]),
    ]:
        fpr, tpr, _ = roc_curve(y, scores)
        ax.plot(fpr, tpr, lw=2, label=f"{name}: AUC {auc:.6f}")
    ax.plot([0,1], [0,1], "--", color="gray")
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.legend(loc="lower right")
save("roc_comparison", "Anomaly detector ROC comparison", roc_comparison)

# 19: PCA scree
bars(
    "pca_scree", "Principal component explained variance",
    [f"PC{i}" for i in range(1,9)],
    np.array(pc["explained_ratio"])*100,
    "Explained variance (%)"
)

# 20: Cumulative PCA variance
def cumulative(ax):
    ax.plot(
        range(1,9), np.cumsum(pc["explained_ratio"])*100,
        marker="o", color=BLUE, lw=2
    )
    ax.axhline(90, color=GOLD, linestyle="--", label="90% target")
    ax.axvline(pc["k"], color=GREEN, linestyle=":", label="Selected components")
    ax.set_xlabel("Principal components")
    ax.set_ylabel("Cumulative variance (%)")
    ax.legend()
save("pca_cumulative", "PCA dimensionality selection", cumulative)

# 21: Reconstruction error
line(
    "pca_reconstruction", "Eckart-Young reconstruction behaviour",
    range(1,9), pc["mean_error_by_k"],
    "Retained components", "Mean squared reconstruction error"
)

# 22: PCA scores
bars(
    "pca_category_scores", "PCA anomaly scores by incident category",
    list(pc["scores_by_category"]),
    list(pc["scores_by_category"].values()),
    "Mean reconstruction error"
)

# 23: Gaussian covariance
heatmap(
    "gaussian_covariance", "Gaussian normal-behaviour covariance",
    gm["cov"], FEATURES
)

# 24: Mahalanobis score distributions
def gaussian_scores(ax):
    groups = [p_gauss[te.category.to_numpy()==i] for i in range(4)]
    ax.boxplot(groups, tick_labels=["Normal", "CPU", "Memory", "Network"])
    ax.axhline(ga["chi2_threshold"], color=GOLD, linestyle="--", label="Chi-square threshold")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylabel("Squared Mahalanobis distance")
    ax.legend()
save("mahalanobis_scores", "Statistical anomaly detection threshold", gaussian_scores)

# 25: Gaussian category recall
bars(
    "gaussian_recall", "Gaussian detection recall by root cause",
    list(ga["per_category_recall"]),
    [100*x for x in ga["per_category_recall"].values()],
    "Recall (%)", GREEN
)

# 26: Neural network convergence
line(
    "mlp_training_loss", "Neural network learning across 200 epochs",
    [x["epoch"] for x in nn["training_history"]],
    [x["loss"] for x in nn["training_history"]],
    "Epoch", "Regularised training loss", True
)

# 27: Neural confusion matrix
heatmap(
    "mlp_confusion", "Root-cause classifier confusion matrix",
    np.array(nn["confusion_matrix"]),
    ["Normal", "CPU", "Memory", "Network"], "d"
)

# 28: Neural classifier F1
bars(
    "mlp_class_f1", "Root-cause classification F1 by category",
    list(nn["per_class_f1"]),
    [100*x for x in nn["per_class_f1"].values()],
    "F1 score (%)", GREEN
)

# 29: Integrated batch scoring
def batch_performance(ax):
    ev = inc["evaluation"]
    keys = ["precision", "recall", "f1", "root_cause_accuracy_on_detected"]
    labels = ["Precision", "Recall", "F1", "Root-cause accuracy"]
    values = [100*ev[k] for k in keys]
    b = ax.bar(labels, values, color=[GREEN, BLUE, TEAL, GREEN])
    ax.bar_label(b, fmt="%.2f%%")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Performance (%)")
    ax.set_xlabel(f'{inc["rows"]} unseen records | {inc["alerts"]} alerts')
save("batch_performance", "Integrated batch scorer performance", batch_performance)

# 30: Newton challenge
def newton_convergence(ax):
    ax.semilogy(
        [v["iteration"] for v in nw["history"]],
        [max(v["gradient_norm"], 1e-16) for v in nw["history"]],
        marker="o", lw=2.5, color=TEAL
    )
    ax.axhline(1e-10, color=GOLD, linestyle="--", label="Convergence tolerance")
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel("Gradient norm")
    ax.legend()
    ax.text(
        0.97, 0.95,
        f'Newton: {nw["newton_iterations"]} iterations\n'
        f'GD: {nw["gd_iterations"]} iterations\n'
        f'Runtime speedup: {nw["runtime_speedup"]:.2f}x',
        transform=ax.transAxes, ha="right", va="top",
        bbox=dict(facecolor="white", edgecolor="#cccccc")
    )
save("newton_convergence", "Newton / IRLS quadratic convergence", newton_convergence)

assert len(manifest) == 30
assert len(set(manifest)) == 30
assert len(list(OUT.glob("*.png"))) == 30

(OUT / "manifest.json").write_text(
    json.dumps({
        "author": AUTHOR,
        "graphics": len(manifest),
        "source": "Actual laboratory datasets, models and reports",
        "files": manifest,
    }, indent=2)
)

print("="*50)
print("PASS: All 30 engineering graphics generated")
print("PASS: All PNG files verified")
print("="*50)
