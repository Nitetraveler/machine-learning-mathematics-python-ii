"""PCA using SVD and reconstruction-error scoring."""
import json

import numpy as np

from common import (
    load, Standardizer, FEATURES, MODELS, REPORTS
)
from metrics import roc_auc


def pca_fit(X):
    mu = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(
        X - mu, full_matrices=False
    )
    return mu, Vt, S ** 2 / (X.shape[0] - 1)


def reconstruction_error(X, mu, Vt, k):
    P = Vt[:k]
    X_hat = (X - mu) @ P.T @ P + mu
    return np.sum((X - X_hat) ** 2, axis=1)


def choose_k(ratio, target=0.90):
    return int(
        np.searchsorted(np.cumsum(ratio), target) + 1
    )


def main():
    tr, te = load("train"), load("test")

    normal = tr[tr.category == 0]

    sc = Standardizer().fit(
        normal[FEATURES].to_numpy(float)
    )

    Xn = sc.transform(
        normal[FEATURES].to_numpy(float)
    )

    Xte = sc.transform(
        te[FEATURES].to_numpy(float)
    )

    yte = te["incident"].to_numpy(int)
    n, d = Xn.shape

    mu, Vt, ev = pca_fit(Xn)
    ratio = ev / ev.sum()

    eig = np.sort(
        np.linalg.eigvalsh(np.cov(Xn, rowvar=False))
    )[::-1]

    d_eig = float(np.abs(eig - ev).max())

    from sklearn.decomposition import PCA

    sk = PCA(svd_solver="full").fit(Xn)

    d_ratio = float(
        np.abs(sk.explained_variance_ratio_ - ratio).max()
    )

    d_comp = float(
        np.abs(
            np.abs(sk.components_) - np.abs(Vt)
        ).max()
    )

    print("component  variance   ratio  cumulative")

    for i, (e, r, c) in enumerate(
        zip(ev, ratio, np.cumsum(ratio)), 1
    ):
        print(
            f"PC{i:<8d} {e:8.4f} "
            f"{r:6.3f} {c:6.3f}"
        )

    print(f"max |eig(cov) - SVD| = {d_eig:.2e}")
    print(f"max |ratio ours - sklearn| = {d_ratio:.2e}")
    print(f"max |components difference| = {d_comp:.2e}")

    k = choose_k(ratio, 0.90)

    print(f"k for >= 90% explained variance: {k}")

    print(
        "PC1 loadings: "
        + ", ".join(
            f"{f}={v:+.2f}"
            for f, v in zip(FEATURES, Vt[0])
        )
    )

    err_k = float(
        reconstruction_error(Xn, mu, Vt, k).mean()
    )

    theory = float(ev[k:].sum() * (n - 1) / n)

    full = float(
        reconstruction_error(Xn, mu, Vt, d).max()
    )

    by_k = [
        float(
            reconstruction_error(Xn, mu, Vt, j).mean()
        )
        for j in range(1, d + 1)
    ]

    print(f"Mean reconstruction error: {err_k:.8f}")
    print(f"Theoretical error: {theory:.8f}")
    print(f"Identity gap: {abs(err_k-theory):.2e}")
    print(f"Full-rank reconstruction error: {full:.2e}")

    s_te = reconstruction_error(Xte, mu, Vt, k)
    auc = roc_auc(yte, s_te)

    print(f"Test ROC AUC: {auc:.6f}")

    scores_by_category = {}

    for c, name in enumerate([
        "normal", "cpu_saturation",
        "memory_leak", "network_degradation"
    ]):
        score = float(
            s_te[te.category.to_numpy() == c].mean()
        )

        scores_by_category[name] = score

        print(f"Mean score {name:20s}: {score:.4f}")

    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    np.savez(
        MODELS / "pca.npz",
        mu=mu, Vt=Vt, ev=ev, k=k,
        mean=sc.mean_, std=sc.std_,
    )

    report = {
        "k": k,
        "explained_ratio": ratio.tolist(),
        "max_diff_eig_vs_svd": d_eig,
        "max_diff_sklearn_ratio": d_ratio,
        "max_diff_sklearn_components": d_comp,
        "identity_gap": abs(err_k - theory),
        "full_rank_error": full,
        "mean_error_by_k": by_k,
        "test_auc": auc,
        "scores_by_category": scores_by_category,
        "normal_training_rows": len(normal),
    }

    (REPORTS / "pca.json").write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    main()
