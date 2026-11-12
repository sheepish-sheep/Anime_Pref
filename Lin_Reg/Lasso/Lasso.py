import sys
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import Lasso

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from common import run_any_model
from plot_helpers import pred_vs_actual, top_coefs, cv_curve, coef_path

def lasso(X_train, X_test, y_train, y_test, cv, base_mae, cols):
    #Find best alpha value 
    log_space_val = np.logspace(-4, 0, 13)
    results = []
    for items in log_space_val:
        p_value = make_pipeline(StandardScaler(), Lasso(alpha=items, max_iter=50000))
        temp_score = cross_val_score(p_value, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
        p_value.fit(X_train, y_train)
        nz = (p_value[-1].coef_ != 0).sum()
        results.append((items, -temp_score.mean(), temp_score.std(), nz))
        print(f"alpha={items:.4f}  CV MAE={-temp_score.mean():.3f} +- {temp_score.std():.3f}  nonzero={nz}")

    best_alpha = min(results, key=lambda r: r[1])[0]
    print("best alpha:", best_alpha)
    pipe = make_pipeline(StandardScaler(), Lasso(alpha=best_alpha, max_iter=50000))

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
    cv_curve([r[0] for r in results], [r[1] for r in results], [r[2] for r in results], 
                baseline=-base_mae, reference=0.664)
    coef_path(pipe, X_train, y_train, log_space_val, cols[1:])
    top_coefs(coefs)

    return {"model": "Lasso", "cv_mae": mae.mean(), "cv_mae_std": mae.std(), "cv_r2": r2.mean()}
    
if __name__ == "__main__":
    print(run_any_model(lasso))