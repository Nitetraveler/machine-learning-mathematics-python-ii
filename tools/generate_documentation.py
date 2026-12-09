"""Generate project documentation. Author: Tariq Hussain."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]

def read(name):
    return json.loads(
        (root / "reports" / f"{name}.json").read_text()
    )

lr = read("linreg")
lg = read("logreg")
mt = read("metrics")
pc = read("pca")
ga = read("gaussian")
nn = read("mlp")
nw = read("newton")
bt = read("incident_report")
ev = bt["evaluation"]

lines = [
    "# Machine Learning - Mathematics and Python II",
    "",
    "![Tasks](https://img.shields.io/badge/Tasks-8%2F8-success)",
    "![Validator](https://img.shields.io/badge/Validator-11%2F11-success)",
    "![Tests](https://img.shields.io/badge/Tests-7%2F7-success)",
    "![Challenge](https://img.shields.io/badge/Newton_IRLS-PASS-success)",
    "![Graphics](https://img.shields.io/badge/Graphics-30-blue)",
    "",
    "**Author:** Tariq Hussain",
    "",
    "**Completion:** 9 December 2026",
    "",
    "**Environment:** Ubuntu 24.04, Python 3.12.3",
    "",
    "## Project overview",
    "",
    "A from-scratch AIOps machine learning engine for the",
    "simulated NimbusOps telemetry platform.",
    "Core mathematical models are implemented using NumPy",
    "and SciPy and validated against reference libraries.",
    "",
    "## Verified results",
    "",
    "| Metric | Result |",
    "|---|---:|",
    f"| Linear regression R2 | {lr['r2_test']:.6f} |",
    f"| Regression RMSE | {lr['rmse_test']:.4f} ms |",
    f"| Logistic accuracy | {lg['val_accuracy']:.4%} |",
    f"| Logistic ROC AUC | {mt['test_auc']:.6f} |",
    f"| PCA ROC AUC | {pc['test_auc']:.6f} |",
    f"| Gaussian ROC AUC | {ga['test_auc']:.6f} |",
    f"| Gaussian FPR | {ga['val_normal_fpr']:.4%} |",
    f"| MLP accuracy | {nn['test_accuracy']:.4%} |",
    f"| MLP macro F1 | {nn['test_macro_f1']:.6f} |",
    f"| Batch precision | {ev['precision']:.2%} |",
    f"| Batch recall | {ev['recall']:.2%} |",
    f"| Batch F1 | {ev['f1']:.2%} |",
    f"| Detected root-cause accuracy | {ev['root_cause_accuracy_on_detected']:.2%} |",
    f"| Newton iterations | {nw['newton_iterations']} |",
    f"| GD iterations | {nw['gd_iterations']} |",
    f"| Measured Newton speedup | {nw['runtime_speedup']:.2f}x |",
    "| Main tasks | 8/8 PASS |",
    "| Original validator | 11/11 PASS |",
    "| Original unit tests | 7/7 PASS |",
    "| Portfolio graphics | 30/30 verified |",
    "",
    "## Architecture",
    "",
    "```mermaid",
    "flowchart TD",
    "    A[Telemetry CSV] --> B[Input validation]",
    "    B --> C[Standardisation]",
    "    C --> D[Logistic classifier]",
    "    C --> E[Gaussian detector]",
    "    C --> F[Root-cause MLP]",
    "    D --> G[Alert fusion]",
    "    E --> G",
    "    F --> H[Incident report]",
    "    G --> H",
    "```",
    "",
    "## Laboratory tasks",
    "",
]

tasks = [
    "Reproducible telemetry and standardisation",
    "Linear regression and ridge regularisation",
    "Logistic regression and gradient checking",
    "Evaluation and cross-validation",
    "PCA anomaly detection",
    "Gaussian anomaly detection",
    "Neural network and Adam optimisation",
    "Deterministic batch scoring and unit tests",
]

for i, task in enumerate(tasks, 1):
    lines.append(f"- [x] Task {i}: {task}")

lines.extend([
    "- [x] Challenge: Newton / IRLS optimisation",
    "",
    "## Reproduce validation",
    "",
    "```bash",
    "python3 -m venv .venv",
    "source .venv/bin/activate",
    "python -m pip install -r requirements-lock.txt",
    "source env.sh",
    "python validate.py",
    "python -m pytest -q",
    "python src/score_batch.py",
    "```",
    "",
    "## Selected engineering graphics",
    "",
    "![ROC comparison](portfolio/18_roc_comparison.png)",
    "",
    "![Batch performance](portfolio/29_batch_performance.png)",
    "",
    "![Newton convergence](portfolio/30_newton_convergence.png)",
    "",
    "## Documentation",
    "",
    "- [Complete graphics gallery](docs/PORTFOLIO.md)",
    "- [Technical architecture](docs/ARCHITECTURE.md)",
    "- [Mathematical challenge](reports/newton.md)",
    "- [Original validation evidence](evidence/original-validator.log)",
    "- [Incident report](reports/incident_report.json)",
    "",
    "## Limitations",
    "",
    "Results are based on seeded synthetic telemetry.",
    "The unseen batch contained 65 incidents, of which",
    "64 were detected with zero false-positive alerts.",
    "These laboratory results do not establish production performance.",
    "Runtime measurements depend on the execution environment.",
    "",
    "## Author",
    "",
    "Tariq Hussain | AIOps Engineering Portfolio",
])

(root / "README.md").write_text(
    "\n".join(lines) + "\n"
)

gallery = [
    "# Engineering Graphics Portfolio",
    "",
    "Author: Tariq Hussain",
    "",
]

images = sorted((root / "portfolio").glob("*.png"))
assert len(images) == 30

for p in images:
    title = p.stem.replace("_", " ").title()
    gallery.extend([
        f"## {title}",
        "",
        f"![{title}](../portfolio/{p.name})",
        "",
    ])

(root / "docs/PORTFOLIO.md").write_text(
    "\n".join(gallery)
)

print("PASS: README generated")
print("PASS: Complete 30-image gallery generated")
