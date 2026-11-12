import sys
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from common import run_any_model
from plot_helpers import pred_vs_actual, cv_curve

def knn(X_train, X_test, y_train, y_test, cv, base_mae, cols):
    # only the 7 numeric columns
    X_train = X_train[:, :7]
    X_test = X_test[:, :7]

    #Find best k value
    k_values = [1, 3, 5, 7, 11, 15, 21, 31, 51]
    results = []
    for items in k_values:
        p_value = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=items, weights="distance"))
        temp_score = cross_val_score(p_value, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
        results.append((items, -temp_score.mean(), temp_score.std()))
        print(f"k={items:.4f}  CV MAE={-temp_score.mean():.3f} +- {temp_score.std():.3f} ")

    best_k = min(results, key=lambda r: r[1])[0]
    print("best k:", best_k)
    pipe = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=best_k, weights="distance"))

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
    cv_curve([r[0] for r in results], [r[1] for r in results], [r[2] for r in results],
                param_name="k", baseline=-base_mae, reference=0.664)

    return {"model": "kNN", "cv_mae": mae.mean(), "cv_mae_std": mae.std(), "cv_r2": r2.mean()}

if __name__ == "__main__":
    print(run_any_model(knn))
