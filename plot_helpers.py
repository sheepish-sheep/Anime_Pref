"""
Plot helpers for the anime-pref linear models.

Put this file in the project root (next to common.py) and import it:
    from plot_helpers import pred_vs_actual, top_coefs, cv_curve, coef_path, model_comparison

Every function saves a PNG into an `outputs/` folder next to the script that called it
(e.g. Lin_Reg/Lasso/outputs/), creating the folder if needed. Pass out_dir=... to override.
Figures are closed after saving, so nothing pops up unless you pass show=True.
"""

from pathlib import Path
import inspect
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import clone


def _caller_out_dir():
    """outputs/ folder next to the script that called the plot function."""
    this_file = Path(__file__).resolve()
    for frame in inspect.stack():
        f = Path(frame.filename).resolve()
        if f != this_file and f.suffix == ".py":
            return f.parent / "outputs"
    return Path.cwd() / "outputs"


def _save(fig, out_dir, name, show):
    out_dir = Path(out_dir) if out_dir is not None else _caller_out_dir()
    out_dir.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / name, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def pred_vs_actual(y_test, y_pred, title="Predicted vs actual", show=False, out_dir=None):
    """
    WHAT: each test show is a dot. x = your real score, y = what the model predicted.
          The dashed line is y = x (a perfect prediction).
    WHY:  shows how close predictions are and *where* the model goes wrong.
          Expect the dots to be squeezed toward the middle: high scores predicted too low,
          low scores too high. That's "regression to the mean", and it's what regularization
          and weak features both cause.
    """
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.15, 0.15, len(y_test))  # spread out stacked integer scores

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(np.asarray(y_test) + jitter, y_pred, alpha=0.5, s=18)
    lo = min(np.min(y_test), np.min(y_pred)) - 0.5
    hi = max(np.max(y_test), np.max(y_pred)) + 0.5
    ax.plot([lo, hi], [lo, hi], "--", color="gray", label="perfect (y = x)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("actual score")
    ax.set_ylabel("predicted score")
    ax.set_title(title)
    ax.legend()
    _save(fig, out_dir, "pred_vs_actual.png", show)


def top_coefs(coefs, n=15, title="Top coefficients (scaled)", show=False, out_dir=None):
    """
    WHAT: horizontal bars for the n largest weights (by absolute value).
          `coefs` is a pandas Series: index = feature names, values = scaled weights.
          Positive (right) pushes the predicted score up; negative (left) pushes it down.
    WHY:  shows what the model is actually using. Compare across folders:
          plain linear regression -> big, noisy weights on rare studios;
          Ridge -> same features, smaller weights;
          Lasso -> fewer features, most others exactly 0.
    """
    top = coefs[coefs != 0].sort_values(key=abs, ascending=False).head(n)[::-1]
    colors = ["tab:blue" if v > 0 else "tab:red" for v in top.values]

    fig, ax = plt.subplots(figsize=(7, 0.35 * len(top) + 1.5))
    ax.barh(top.index, top.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("weight (per 1 std of the feature)")
    ax.set_title(title)
    _save(fig, out_dir, "top_coefs.png", show)


def cv_curve(params, cv_means, cv_stds, param_name="alpha",
             baseline=None, reference=None, reference_label="plain linear regression",
             title=None, show=False, out_dir=None):
    """
    WHAT: CV MAE (with a +/- 1 std band) for each value of the regularization knob.
          Optional horizontal lines: the dummy baseline, and a reference model
          (e.g. plain linear regression's CV MAE).
    WHY:  this is the bias-variance tradeoff in one picture.
          Left side (weak penalty)  -> overfits (high variance), error is high.
          Right side (strong penalty) -> underfits (high bias), drifts up to the baseline.
          The bottom of the U is the best setting. If the best point is at an edge,
          widen your range.
    For logistic regression pass param_name="C": the U is mirrored, because small C = strong penalty.
    """
    params = np.asarray(params)
    m = np.asarray(cv_means)
    s = np.asarray(cv_stds)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(params, m, marker="o", label="CV MAE")
    ax.fill_between(params, m - s, m + s, alpha=0.2)
    best = np.argmin(m)
    ax.scatter([params[best]], [m[best]], color="red", zorder=3,
               label=f"best {param_name} = {params[best]:.4g}")
    if baseline is not None:
        ax.axhline(baseline, linestyle="--", color="gray", label="baseline (dummy)")
    if reference is not None:
        ax.axhline(reference, linestyle=":", color="black", label=reference_label)
    ax.set_xscale("log")
    ax.set_xlabel(param_name)
    ax.set_ylabel("CV MAE (lower is better)")
    ax.set_title(title or f"CV MAE vs {param_name}")
    ax.legend()
    _save(fig, out_dir, f"cv_vs_{param_name}.png", show)


def coef_path(pipe, X_train, y_train, alphas, feature_names,
              highlight=8, title=None, show=False, out_dir=None):
    """
    WHAT: refits the pipeline at every alpha and draws one line per feature:
          that feature's weight as alpha grows. The `highlight` biggest features are
          coloured and labelled; the rest are faint grey.
    WHY:  the classic L2 vs L1 picture.
          Ridge: every line shrinks smoothly toward 0 but never reaches it.
          Lasso: lines hit exactly 0 one by one; the last survivors are the most useful features.
          Put the Ridge and Lasso versions side by side for the quiz.
    `pipe` must end with the model and the model must take `alpha` (Ridge, Lasso, ElasticNet).
    """
    alphas = np.asarray(alphas)
    path = []
    for a in alphas:
        p = clone(pipe)
        p[-1].set_params(alpha=a)
        p.fit(X_train, y_train)
        path.append(p[-1].coef_)
    path = np.array(path)                      # shape: (n_alphas, n_features)

    biggest = np.argsort(-np.abs(path).max(axis=0))[:highlight]

    fig, ax = plt.subplots(figsize=(8, 5))
    for j in range(path.shape[1]):
        if j not in biggest:
            ax.plot(alphas, path[:, j], color="lightgray", linewidth=0.7)
    for j in biggest:
        ax.plot(alphas, path[:, j], linewidth=2, label=str(feature_names[j]))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("alpha (penalty strength)")
    ax.set_ylabel("weight (scaled)")
    model_name = type(pipe[-1]).__name__
    ax.set_title(title or f"{model_name} coefficient path")
    ax.legend(fontsize=8, loc="best")
    _save(fig, out_dir, f"coef_path_{model_name.lower()}.png", show)


def model_comparison(names, means, stds, metric="CV MAE",
                     title="Model comparison", fname="model_comparison.png", show=False, out_dir=None):
    """
    WHAT: one bar per model with +/- 1 std error bars.
    WHY:  the summary of the whole folder. If two bars' error bars overlap a lot,
          you can't really say one model is better. Put the baseline in as its own bar
          so every model is judged against "just guess the average".
    For R^2 pass metric="CV R2" (higher is better there).
    """
    fig, ax = plt.subplots(figsize=(1.1 * len(names) + 2, 4.5))
    ax.bar(names, means, yerr=stds, capsize=4, color="tab:blue", alpha=0.8)
    ax.set_ylabel(metric)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _save(fig, out_dir, fname, show)