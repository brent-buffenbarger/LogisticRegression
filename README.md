# Logistic Regression: Scratch vs scikit-learn

A compact, single-feature logistic regression comparison using the breast cancer dataset from scikit-learn. The goal is to implement logistic regression “from scratch,” then compare against scikit-learn’s solver and visualize both results.

## Overview
- Build a probabilistic classifier: \(p(x) = \sigma(w\,x + b)\), where \(\sigma\) is the sigmoid.
- Optimize parameters \(w,b\) via maximum likelihood (cross-entropy) with a numerically stable logits loss.
- Compare learned parameters and curves to `sklearn.linear_model.LogisticRegression`.

## Files
- `logistic_regression_scratch.ipynb`
  - Loads the dataset and uses the feature `mean concave points`.
  - Implements logistic regression with logits \(z = w\,x + b\) and sigmoid \(\sigma(z)\).
  - Trains via gradient descent using per-sample loss: `logaddexp(0, z) - y*z`.
  - Visualizes: data scatter + sigmoid curve and the straight log-odds line \(w\,x + b\).
- `logistic_regression_scikit.ipynb`
  - Fits `sklearn.linear_model.LogisticRegression` on the same feature.
  - Extracts `coef_` and `intercept_` (\(w\) and \(b\)) and overlays the sigmoid.

## Dataset
- Source: `sklearn.datasets.load_breast_cancer(as_frame=True)`.
- Binary labels in `target`. For clarity, only `mean concave points` is used.

## Theory (brief)
- Linear log-odds: \(\log\frac{p}{1-p} = w\,x + b\).
- Probability via sigmoid: \(p(x) = \frac{1}{1 + e^{-(w\,x + b)}}\).
- Negative log-likelihood (Bernoulli): \(L = -\sum [y\,\log p + (1-y)\,\log(1-p)]\).
- With logits \(z = w\,x + b\), per-sample loss: `softplus(z) - y*z`, where `softplus(z) = log(1 + exp(z))`. Use `np.logaddexp(0, z)` for stability.

## Fair Comparison Tips
- Initialization: start scratch with `w=0`, `b=0` to avoid saturation.
- Learning rate: use a small `alpha` (e.g., 0.005–0.02).
- Regularization: scikit-learn uses L2 by default (`C=1.0`). To approximate unregularized, set `C=1e6`.
- Feature scaling: optionally standardize the feature; apply the same transform to both implementations.
- Plotting in VS Code: call `.show()` on Plotly figures to ensure rendering.

## Setup (macOS)
```zsh
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy plotly scikit-learn
```

## How to Run
- Open this folder in VS Code.
- Run all cells in both notebooks.
- Compare printed `w`, `b`, and inspect plots. Curves should align when preprocessing, regularization, and training hyperparameters match.

## Troubleshooting
- Sigmoid looks nearly flat or vertical: reduce `|w|`, lower `alpha`, or standardize `X`.
- Log-odds line “tapers” at ends: avoid computing logit from saturated probabilities; use the linear form `w*x + b` or clip `p` before `log(p/(1-p))`.
- Loss diverges or yields NaN/inf: use `np.logaddexp`, smaller `alpha`, and safer initialization.

## Further Exploration
You can extend the notebooks with additional logic to explore more aspects of logistic regression:

- [ ] Multi-feature logistic regression (use multiple predictors)
- [ ] Feature scaling and `Pipeline` integration (standardize for stability)
- [ ] Solver comparison: `lbfgs`, `liblinear`, `saga` (performance/convergence)
- [ ] Regularization study: L1 vs L2; tune `C` and observe sparsity
- [ ] Decision boundary visualization and metrics: ROC curve, AUC
- [ ] Precision–Recall curves and threshold tuning for different objectives
- [ ] Class imbalance handling: `class_weight`, oversampling/undersampling (e.g., SMOTE)
- [ ] Probability calibration: Platt scaling and isotonic regression
- [ ] Cross-validation and hyperparameter search (`GridSearchCV`/`RandomizedSearchCV`)
- [ ] Polynomial features and interaction terms (non-linear decision boundaries)
- [ ] Interpretability: odds ratios, coefficient scaling, SHAP/feature importance
- [ ] Confidence intervals via bootstrapping (w, b and predicted probabilities)
- [ ] Numerical stability and gradient checking in the scratch implementation
- [ ] Multiclass extension (softmax/logistic regression for >2 classes)