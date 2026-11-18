import sys
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import cross_validate, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import Lasso
from sklearn.compose import ColumnTransformer

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from common import run_any_model
from plot_helpers import pred_vs_actual, top_coefs, cv_curve, coef_path

num_idx = list(range(7))   # the 7 numeric columns

poly_cut = ColumnTransformer([("poly", PolynomialFeatures(2, include_bias=False), num_idx)], remainder="passthrough",)

def poly(X_train, X_test, y_train, y_test, cv, base_mae, cols):
    # Search every alpha
    log_space_val = np.logspace(-4, 0, 13)
    pipe = make_pipeline(poly_cut, StandardScaler(), Lasso(max_iter=50000))
    param_grid = {"lasso__alpha": log_space_val}
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    grid.fit(X_train, y_train)
    best_alpha = grid.best_params_["lasso__alpha"]
    print("best alpha:", best_alpha, "CV MAE:", -grid.best_score_)
    pipe = grid.best_estimator_

    #
    #Actual Cross Val
    res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["neg_mean_absolute_error", "r2"])
    mae = -res["test_neg_mean_absolute_error"]
    r2 = res["test_r2"]
    print("fold MAEs:", mae)
    print("CV MAE:", mae.mean(), "+-", mae.std())
    print("CV R2: ", r2.mean(), "+-", r2.std())

    #Train final model and print results
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    print("Test MAE: ", mean_absolute_error(y_test, y_pred))
    print("Test R2: ", r2_score(y_test, y_pred))

    #Weights
    coefs = pd.Series(pipe[-1].coef_, index=pipe[0].get_feature_names_out())
    top = coefs.sort_values(key=abs, ascending=False).head(10)
    print(top)
    print("intercept:", pipe[-1].intercept_)

    #Actual
    raw = pd.Series(pipe[-1].coef_ / pipe[1].scale_, index=pipe[0].get_feature_names_out())
    print(raw.sort_values(key=abs, ascending=False).head(10))

    print("kept:", (coefs != 0).sum(), "of", len(coefs))
    print(coefs[coefs != 0].sort_values(key=abs, ascending=False))

    orig = list(cols[1:])
    num_names = [orig[i] for i in num_idx]

    def readable(name):
        if name.startswith("poly__"):
            return re.sub(r"x(\d+)", lambda m: num_names[int(m.group(1))], name[len("poly__"):])
        if name.startswith("remainder__x"):
            return orig[int(name[len("remainder__x"):])]
        return name
    feat_names = [readable(n) for n in pipe[0].get_feature_names_out()]

    #graphs
    pred_vs_actual(y_test, y_pred)
    r = grid.cv_results_
    alphas = np.array(r["param_lasso__alpha"]).astype(float)
    cv_curve(alphas, -r["mean_test_score"], r["std_test_score"], baseline=base_mae, reference=0.664)
    coef_path(pipe, X_train, y_train, log_space_val, cols[1:])
    coefs_names = pd.Series(pipe[-1].coef_, index=feat_names)
    top_coefs(coefs_names)

    x = np.concatenate([X_train, X_test])[:, 1]   # "mean" column
    y_all = np.concatenate([y_train, y_test])
    # fits on mean alone, just for the picture
    lin = np.polyfit(x, y_all, 1)
    quad = np.polyfit(x, y_all, 2)
    xs = np.linspace(x.min(), x.max(), 200)
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(y_all))  # spread out stacked integer scores
    plt.figure(figsize=(8, 5))
    plt.scatter(x, y_all + jitter, alpha=0.4, s=15, label="shows")
    plt.plot(xs, np.polyval(lin, xs), label="linear", linewidth=2)
    plt.plot(xs, np.polyval(quad, xs), label="degree 2", linewidth=2)
    plt.xlabel("MAL score (mean)")
    plt.ylabel("my score")
    plt.title("My score vs MAL score")
    plt.legend()
    plt.tight_layout()
    out = Path(__file__).parent / "outputs"
    out.mkdir(exist_ok=True)
    plt.savefig(out / "score_vs_mal.png", dpi=150)

    return {"model": "Poly", "cv_mae": mae.mean(), "cv_mae_std": mae.std(), "cv_r2": r2.mean()}

if __name__ == "__main__":
    print(run_any_model(poly))
