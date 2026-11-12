import sys
from pathlib import Path
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import ElasticNetCV

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from common import run_any_model

def elastic_net(X_train, X_test, y_train, y_test, cv, base_mae, cols):
    pipe = make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0], cv=cv, max_iter=10000))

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

    print("alpha:", pipe[-1].alpha_, "l1_ratio:", pipe[-1].l1_ratio_)
    print("kept:", (coefs != 0).sum(), "of", len(coefs))
    print(coefs[coefs != 0].sort_values(key=abs, ascending=False))

    return {"model": "Elastic_Net", "cv_mae": mae.mean(), "cv_mae_std": mae.std(), "cv_r2": r2.mean()}

if __name__ == "__main__":
    print(run_any_model(elastic_net))
