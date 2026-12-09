"""Newton/IRLS for L2-regularised logistic regression.

Author: Tariq Hussain
"""
import json
import time

import numpy as np

from common import load, sigmoid, REPORTS

import logreg


NEWTON_HISTORY = []


def fit_newton(
    X, y, lam=0.01,
    tol=1e-10, max_iter=50
):
    n, d = X.shape

    w = np.zeros(d)

    D = np.diag(logreg.penalty_mask(d))

    NEWTON_HISTORY.clear()

    for it in range(1, max_iter + 1):

        g = logreg.gradient(w, X, y, lam)

        gnorm = float(np.linalg.norm(g))

        value = logreg.loss(w, X, y, lam)

        NEWTON_HISTORY.append({
            "iteration": it,
            "gradient_norm": gnorm,
            "loss": value,
        })

        print(
            f"Newton iteration {it:02d}: "
            f"gradient norm={gnorm:.10e} "
            f"loss={value:.10f}"
        )

        if gnorm < tol:
            return w, it

        p = sigmoid(X @ w)

        s = p * (1.0 - p)

        H = (
            X.T @ (X * s[:, None]) / n
            + lam * D
        )

        assert np.allclose(H, H.T)

        assert np.linalg.eigvalsh(H).min() > 0

        step = np.linalg.solve(H, g)

        w = w - step

    raise RuntimeError(
        "Newton method did not converge"
    )


def main():

    Xtr, ytr, _ = logreg.prepare(
        load("train")
    )

    lam = 0.01

    print("Training rows:", len(ytr))
    print("Parameters:", Xtr.shape[1])
    print("Regularisation:", lam)

    print("\n========== NEWTON OPTIMISATION ==========")

    start = time.perf_counter()

    w_newton, newton_iters = fit_newton(
        Xtr, ytr, lam
    )

    newton_time = time.perf_counter() - start

    print("\n========== GRADIENT DESCENT ==========")

    start = time.perf_counter()

    w_gd, gd_info = logreg.fit(
        Xtr, ytr, lam=lam
    )

    gd_time = time.perf_counter() - start

    diff = float(
        np.abs(w_newton - w_gd).max()
    )

    newton_grad = float(
        np.linalg.norm(
            logreg.gradient(
                w_newton, Xtr, ytr, lam
            )
        )
    )

    newton_loss = logreg.loss(
        w_newton, Xtr, ytr, lam
    )

    gd_loss = logreg.loss(
        w_gd, Xtr, ytr, lam
    )

    print("\n========== OPTIMISER COMPARISON ==========")

    print(f"Newton iterations: {newton_iters}")
    print(f"GD iterations: {gd_info['iterations']}")

    print(f"Newton time: {newton_time:.8f} seconds")
    print(f"GD time: {gd_time:.8f} seconds")

    print(f"Newton loss: {newton_loss:.12f}")
    print(f"GD loss: {gd_loss:.12f}")

    print(f"Maximum weight difference: {diff:.10e}")
    print(f"Final Newton gradient norm: {newton_grad:.10e}")

    iteration_ratio = (
        gd_info["iterations"] / newton_iters
    )

    speedup = gd_time / newton_time

    print(f"Iteration reduction factor: {iteration_ratio:.2f}x")
    print(f"Measured runtime speedup: {speedup:.2f}x")

    assert newton_iters < 15
    assert diff < 1e-5
    assert newton_grad < 1e-10
    assert abs(newton_loss - gd_loss) < 1e-10

    report = {
        "author": "Tariq Hussain",
        "lambda": lam,
        "newton_iterations": newton_iters,
        "gd_iterations": gd_info["iterations"],
        "newton_seconds": newton_time,
        "gd_seconds": gd_time,
        "runtime_speedup": speedup,
        "iteration_reduction_factor": iteration_ratio,
        "max_weight_difference": diff,
        "newton_gradient_norm": newton_grad,
        "newton_loss": newton_loss,
        "gd_loss": gd_loss,
        "history": NEWTON_HISTORY,
        "accepted": True,
    }

    (REPORTS / "newton.json").write_text(
        json.dumps(report, indent=2)
    )

    explanation = f"""# Newton / IRLS Challenge

**Author:** Tariq Hussain

## Objective

Compare first-order gradient descent against second-order
Newton optimisation for L2-regularised logistic regression.

Both optimisers use the same training dataset, feature
standardisation, objective function and regularisation.

## Mathematical formulation

Let p = sigmoid(Xw), and let D be the identity matrix
with its intercept entry set to zero.

The gradient is:

    g = X.T @ (p - y) / n + lambda * D @ w

The Hessian is:

    H = X.T @ (X * s[:, None]) / n + lambda * D

where:

    s = p * (1 - p)

The Newton update is:

    w = w - solve(H, g)

No explicit matrix inverse or n-by-n diagonal matrix
is constructed. The intercept is not regularised.

## Measured results

| Measurement | Newton | Gradient descent |
|---|---:|---:|
| Iterations | {newton_iters} | {gd_info['iterations']} |
| Runtime (seconds) | {newton_time:.8f} | {gd_time:.8f} |
| Final objective | {newton_loss:.12f} | {gd_loss:.12f} |

Maximum weight difference: {diff:.10e}

Final Newton gradient norm: {newton_grad:.10e}

Iteration reduction factor: {iteration_ratio:.2f}x

Measured runtime speedup: {speedup:.2f}x

Runtime measurements are environment-dependent.

## Computational complexity

For n training observations and d parameters:

- Gradient descent costs O(n*d) per iteration.
- Newton costs O(n*d^2 + d^3) per iteration.
- Newton stores a d-by-d Hessian, requiring O(d^2) space.
- Gradient descent requires only O(d) additional
  optimiser state, excluding the input dataset.
- L-BFGS approximates inverse-Hessian information using
  a limited history of parameter and gradient changes.

Newton can achieve local quadratic convergence when
the objective satisfies the necessary smoothness and
positive-definiteness conditions.

For this nine-parameter problem, the Hessian is small
and inexpensive to solve. For high-dimensional models,
gradient descent and L-BFGS avoid constructing and
factorising a dense Hessian.

## Acceptance

- Fewer than 15 Newton iterations: PASS
- Maximum weight difference below 1e-5: PASS
- Final gradient norm below 1e-10: PASS
- Equivalent regularised objective: PASS

The previously accepted logistic regression model
was not overwritten.
"""

    (REPORTS / "newton.md").write_text(explanation)

    print("\nChallenge verification: PASS")


if __name__ == "__main__":
    main()
