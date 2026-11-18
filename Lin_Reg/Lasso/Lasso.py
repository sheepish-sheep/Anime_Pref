import sys
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_validate, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import Lasso

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from common import run_any_model
from plot_helpers import pred_vs_actual, top_coefs, cv_curve, coef_path

def lasso(X_train, X_test, y_train, y_test, cv, base_mae, cols):
    # Search every alpha
    log_space_val = np.logspace(-4, 0, 13)
    pipe = make_pipeline(StandardScaler(), Lasso(max_iter=50000))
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
    coefs = pd.Series(pipe[-1].coef_, index=cols[1:])
    top = coefs.sort_values(key=abs, ascending=False).head(10)
    print(top)
    print("intercept:", pipe[-1].intercept_)

    #Actual
    raw = pd.Series(pipe[-1].coef_ / pipe[0].scale_, index=cols[1:])
    print(raw.sort_values(key=abs, ascending=False).head(10))
    print("kept:", (coefs != 0).sum(), "of", len(coefs))
    print(coefs[coefs != 0].sort_values(key=abs, ascending=False))

    #graphs
    pred_vs_actual(y_test, y_pred)
    r = grid.cv_results_
    alphas = np.array(r["param_lasso__alpha"]).astype(float)
    cv_curve(alphas, -r["mean_test_score"], r["std_test_score"], baseline=base_mae, reference=0.664)
    coef_path(pipe, X_train, y_train, log_space_val, cols[1:])
    top_coefs(coefs)

    return {"model": "Lasso", "cv_mae": mae.mean(), "cv_mae_std": mae.std(), "cv_r2": r2.mean()}
    
if __name__ == "__main__":
    print(run_any_model(lasso))