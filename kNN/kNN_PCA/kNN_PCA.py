import sys
from pathlib import Path
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_validate, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from common import run_any_model
from plot_helpers import pred_vs_actual, cv_curve

def knn_PCA(X_train, X_test, y_train, y_test, cv, base_mae, cols):

    # Search every (n_components, k) combo
    pipe = make_pipeline(StandardScaler(), PCA(random_state=0), KNeighborsRegressor(weights="distance"))
    param_grid = {"pca__n_components": [2, 5, 10, 20, 40, 80], "kneighborsregressor__n_neighbors": [5, 11, 21, 31],}
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    grid.fit(X_train, y_train)
    best_n = grid.best_params_["pca__n_components"]
    best_k = grid.best_params_["kneighborsregressor__n_neighbors"]
    print("best n:", best_n, "best k:", best_k, "CV MAE:", -grid.best_score_)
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
    mask = [k == best_k for k in r["param_kneighborsregressor__n_neighbors"]]
    ns = np.array(r["param_pca__n_components"])[mask].astype(int)
    cv_curve(ns, -r["mean_test_score"][mask], r["std_test_score"][mask],
                param_name="n_components", baseline=base_mae, reference=0.474, reference_label="kNN, 7 numeric cols")

    import matplotlib.pyplot as plt
    pca_full = make_pipeline(StandardScaler(), PCA()).fit(X_train)[-1]
    plt.plot(np.arange(1, len(pca_full.explained_variance_ratio_) + 1),
            np.cumsum(pca_full.explained_variance_ratio_))
    plt.xlabel("number of components")
    plt.ylabel("cumulative explained variance")
    plt.savefig(Path(__file__).parent / "outputs" / "pca_explained_variance.png", dpi=150)
    plt.close()

    return {"model": "kNN", "cv_mae": mae.mean(), "cv_mae_std": mae.std(), "cv_r2": r2.mean()}


if __name__ == "__main__":
    print(run_any_model(knn_PCA))




