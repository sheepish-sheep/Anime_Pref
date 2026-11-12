from pathlib import Path
import json
import numpy as np
import pandas as pd
import sys

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.dummy import DummyRegressor

from sklearn.model_selection import cross_validate

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from common import run_any_model
from plot_helpers import pred_vs_actual, top_coefs, cv_curve, coef_path


def reglin(X_train, X_test, y_train, y_test, cv, base_mae, cols):

    pipe = make_pipeline(StandardScaler(), LinearRegression())

    #Cross val scores:
    #  
    #Dummy Baseline
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    dummy = DummyRegressor() 
    baseline = cross_val_score(dummy, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    print("baseline CV MAE:", -baseline.mean())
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
    pred_vs_actual(y_test, y_pred) 

    #Weights
    coefs = pd.Series(pipe[-1].coef_, index=cols[1:])
    top = coefs.sort_values(key=abs, ascending=False).head(10)
    print(top)
    print("intercept:", pipe[-1].intercept_)
    top_coefs(coefs, show = True)

    #Actual
    raw = pd.Series(pipe[-1].coef_ / pipe[0].scale_, index=cols[1:])
    print(raw.sort_values(key=abs, ascending=False).head(10))

    return {"model": "Reg_Lin", "cv_mae": mae.mean(), "cv_mae_std": mae.std(), "cv_r2": r2.mean()}


if __name__ == "__main__":
    print(run_any_model(reglin))