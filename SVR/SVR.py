import sys
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from common import run_any_model
from plot_helpers import pred_vs_actual, top_coefs, cv_curve, coef_path

def svr(X_train, X_test, y_train, y_test, cv, base_mae, cols):

    pipe = make_pipeline(StandardScaler(), SVR(kernel="rbf"))
    param_grid = {"svr__C": np.logspace(-2, 2, 9), "svr__epsilon": [0.1, 0.3, 0.5], "svr__gamma": ["scale", 0.001, 0.01]}
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    grid.fit(X_train, y_train)
    print("best params:", grid.best_params_)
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

    #graphs
    r = grid.cv_results_
    best = grid.best_params_
    mask = [(e == best["svr__epsilon"]) and (g == best["svr__gamma"]) 
                for e, g in zip(r["param_svr__epsilon"], r["param_svr__gamma"])]
    cs = np.array(r["param_svr__C"])[mask].astype(float)
    cv_curve(cs, -r["mean_test_score"][mask], r["std_test_score"][mask],
            param_name="C", baseline=base_mae, reference=0.449, reference_label="Lasso")

    return {"model": "SVR (rbf)", "cv_mae": mae.mean(), "cv_mae_std": mae.std(), "cv_r2": r2.mean()}
    
if __name__ == "__main__":
    print(run_any_model(svr))