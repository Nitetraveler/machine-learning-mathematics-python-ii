# Machine Learning - Mathematics and Python II

![Tasks](https://img.shields.io/badge/Tasks-8%2F8-success)
![Validator](https://img.shields.io/badge/Validator-11%2F11-success)
![Tests](https://img.shields.io/badge/Tests-7%2F7-success)
![Challenge](https://img.shields.io/badge/Newton_IRLS-PASS-success)
![Graphics](https://img.shields.io/badge/Graphics-30-blue)

**Author:** Tariq Hussain

**Completion:** 9 December 2026

**Environment:** Ubuntu 24.04, Python 3.12.3

## Project overview

A from-scratch AIOps machine learning engine for the
simulated NimbusOps telemetry platform.
Core mathematical models are implemented using NumPy
and SciPy and validated against reference libraries.

## Verified results

| Metric | Result |
|---|---:|
| Linear regression R2 | 0.955888 |
| Regression RMSE | 10.3924 ms |
| Logistic accuracy | 98.1667% |
| Logistic ROC AUC | 0.999649 |
| PCA ROC AUC | 0.998052 |
| Gaussian ROC AUC | 0.999879 |
| Gaussian FPR | 0.0948% |
| MLP accuracy | 99.9167% |
| MLP macro F1 | 0.997707 |
| Batch precision | 100.00% |
| Batch recall | 98.46% |
| Batch F1 | 99.22% |
| Detected root-cause accuracy | 100.00% |
| Newton iterations | 8 |
| GD iterations | 1102 |
| Measured Newton speedup | 20.34x |
| Main tasks | 8/8 PASS |
| Original validator | 11/11 PASS |
| Original unit tests | 7/7 PASS |
| Portfolio graphics | 30/30 verified |

## Architecture

```mermaid
flowchart TD
    A[Telemetry CSV] --> B[Input validation]
    B --> C[Standardisation]
    C --> D[Logistic classifier]
    C --> E[Gaussian detector]
    C --> F[Root-cause MLP]
    D --> G[Alert fusion]
    E --> G
    F --> H[Incident report]
    G --> H
```

## Laboratory tasks

- [x] Task 1: Reproducible telemetry and standardisation
- [x] Task 2: Linear regression and ridge regularisation
- [x] Task 3: Logistic regression and gradient checking
- [x] Task 4: Evaluation and cross-validation
- [x] Task 5: PCA anomaly detection
- [x] Task 6: Gaussian anomaly detection
- [x] Task 7: Neural network and Adam optimisation
- [x] Task 8: Deterministic batch scoring and unit tests
- [x] Challenge: Newton / IRLS optimisation

## Reproduce validation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
source env.sh
python validate.py
python -m pytest -q
python src/score_batch.py
```

## Selected engineering graphics

![ROC comparison](portfolio/18_roc_comparison.png)

![Batch performance](portfolio/29_batch_performance.png)

![Newton convergence](portfolio/30_newton_convergence.png)

## Documentation

- [Complete graphics gallery](docs/PORTFOLIO.md)
- [Technical architecture](docs/ARCHITECTURE.md)
- [Mathematical challenge](reports/newton.md)
- [Original validation evidence](evidence/original-validator.log)
- [Incident report](reports/incident_report.json)

## Limitations

Results are based on seeded synthetic telemetry.
The unseen batch contained 65 incidents, of which
64 were detected with zero false-positive alerts.
These laboratory results do not establish production performance.
Runtime measurements depend on the execution environment.

## Author

Tariq Hussain | AIOps Engineering Portfolio
