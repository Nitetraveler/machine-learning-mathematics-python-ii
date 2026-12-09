# Newton / IRLS Challenge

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
| Iterations | 8 | 1102 |
| Runtime (seconds) | 0.00673564 | 0.13703533 |
| Final objective | 0.110099880285 | 0.110099880285 |

Maximum weight difference: 6.7064335735e-07

Final Newton gradient norm: 4.2597455872e-15

Iteration reduction factor: 137.75x

Measured runtime speedup: 20.34x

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
