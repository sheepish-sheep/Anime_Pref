import sys
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_validate, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from common import run_any_model
from plot_helpers import pred_vs_actual, top_coefs, cv_curve

def forest(X_train, X_test, y_train, y_test, cv, base_mae, cols):
    # Search every leaf size
    pipe = make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1))
    param_grid = {"randomforestregressor__min_samples_leaf": [1, 2, 5, 10, 20, 40]}
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    grid.fit(X_train, y_train)
    best_leaf = grid.best_params_["randomforestregressor__min_samples_leaf"]
    print("best leaf:", best_leaf, "CV MAE:", -grid.best_score_)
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
    pred_vs_actual(y_test, y_pred)
    r = grid.cv_results_
    leaves = np.array(r["param_randomforestregressor__min_samples_leaf"]).astype(int)
    cv_curve(leaves, -r["mean_test_score"], r["std_test_score"], param_name="min_samples_leaf", baseline=base_mae,
    reference=0.664, reference_label="Lasso")
    top_coefs(pd.Series(pipe[-1].feature_importances_, index=cols[1:]), title="Feature importances")

    return {"model": "Forest", "cv_mae": mae.mean(), "cv_mae_std": mae.std(), "cv_r2": r2.mean()}

if __name__ == "__main__":
    print(run_any_model(forest))
