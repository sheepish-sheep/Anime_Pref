import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.tree import DecisionTreeRegressor, plot_tree

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from common import run_any_model
from plot_helpers import pred_vs_actual, top_coefs, cv_curve

def tree(X_train, X_test, y_train, y_test, cv, base_mae, cols):
    #Find best d value
    max_depth = [2, 3, 4, 5, 6, 8, 10, 15]
    results = []
    for items in max_depth:
        p_value = make_pipeline(StandardScaler(), DecisionTreeRegressor(max_depth=items, random_state=0))
        temp_score = cross_val_score(p_value, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
        results.append((items, -temp_score.mean(), temp_score.std()))
        print(f"d={items}  CV MAE={-temp_score.mean():.3f} +- {temp_score.std():.3f}  ")

    best_d = min(results, key=lambda r: r[1])[0]
    print("best d:", best_d)
    pipe = make_pipeline(StandardScaler(), DecisionTreeRegressor(max_depth=best_d, random_state=0))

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
                param_name="max_depth", baseline=-base_mae, reference=0.664, reference_label="Lasso")
    top_coefs(pd.Series(pipe[-1].feature_importances_, index=cols[1:]), title="Feature importances")

    small = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X_train, y_train)
    plt.figure(figsize=(18, 8))
    plot_tree(small, feature_names=cols[1:], filled=True, rounded=True, fontsize=9)
    plt.savefig(Path(__file__).parent / "outputs" / "tree_depth3.png", dpi=150, bbox_inches="tight")
    plt.close()

    return {"model": "Tree", "cv_mae": mae.mean(), "cv_mae_std": mae.std(), "cv_r2": r2.mean()}

if __name__ == "__main__":
    print(run_any_model(tree))
