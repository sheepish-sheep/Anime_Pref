import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance 
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from common import run_any_model
from plot_helpers import pred_vs_actual, cv_curve, top_coefs

def mlp(X_train, X_test, y_train, y_test, cv, base_mae, cols):
    pipe = make_pipeline(StandardScaler(), MLPRegressor(max_iter=2000, early_stopping=True, random_state=0))
    param_grid = {"mlpregressor__hidden_layer_sizes": [(8,), (16,), (32,), (64,), (32, 16)], 
    "mlpregressor__alpha": np.logspace(-2, 3, 6)}
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    grid.fit(X_train, y_train)
    print("best params:", grid.best_params_)
    pipe = grid.best_estimator_

    #
    #Actual Cross Val
    seed_maes, seed_r2s = [], []
    for seed in [0, 1, 2, 3, 4]:
        pipe.set_params(mlpregressor__random_state=seed)
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["neg_mean_absolute_error", "r2"])
        seed_maes.append(-res["test_neg_mean_absolute_error"].mean())
        seed_r2s.append(res["test_r2"].mean())
        print(f"seed={seed}  CV MAE={seed_maes[-1]:.3f}  CV R2={seed_r2s[-1]:.3f}")
    mae = np.array(seed_maes)
    r2 = np.array(seed_r2s)
    print("CV MAE over seeds:", mae.mean(), "+-", mae.std())
    print("CV R2 over seeds: ", r2.mean(), "+-", r2.std())

    #Train final model and print results 
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    print("Test MAE: ", mean_absolute_error(y_test, y_pred))
    print("Test R2: ", r2_score(y_test, y_pred))

    #graphs
    r = grid.cv_results_
    best_h = grid.best_params_["mlpregressor__hidden_layer_sizes"]
    mask = np.array([h == best_h for h in r["param_mlpregressor__hidden_layer_sizes"]])
    alphas = np.array(r["param_mlpregressor__alpha"])[mask].astype(float)
    cv_curve(alphas, -r["mean_test_score"][mask], r["std_test_score"][mask],
             param_name="alpha", baseline=base_mae, reference=0.449, reference_label="Lasso")

    best = pipe[-1]
    plt.figure()
    plt.plot(best.loss_curve_, label="training loss")
    plt.plot(1 - np.array(best.validation_scores_), label="1 − validation R²")
    plt.xlabel("epoch")
    plt.legend()
    plt.title(f"MLP training (stopped at epoch {best.n_iter_})")
    plt.savefig(Path(__file__).parent / "outputs" / "loss_curve.png", dpi=150)
    plt.close()

    perm = permutation_importance(pipe, X_test, y_test, scoring="neg_mean_absolute_error", n_repeats=10, random_state=0, n_jobs=-1)
    imp = pd.Series(perm.importances_mean, index=cols[1:])
    print(imp.sort_values(ascending=False).head(10))
    top_coefs(imp, title="MLP permutation importance (MAE increase)")

    return {"model": "MLP", "cv_mae": mae.mean(), "cv_mae_std": mae.std(), "cv_r2": r2.mean()}
    
if __name__ == "__main__":
    print(run_any_model(mlp))