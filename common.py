from pathlib import Path
from collections.abc import Callable
import json
import numpy as np
import pandas as pd

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.dummy import DummyRegressor
from api.features import make_columns, build_matrix

ROOT = Path(__file__).resolve().parent
JSON_PATH = ROOT / "Data" / "cleaned_anime.json"

def run_any_model(fun: Callable):
    X, y, cols = clean_data_helper()
    X_train, X_test, y_train, y_test, cv, base_mae = split_cross_val(X, y)
    return fun(X_train, X_test, y_train, y_test, cv, base_mae, cols)


def clean_data_helper():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Clean away dead shows with no scores or missing values
    shows = [d for d in data
             if d["my_score"] > 0
             and (d["episodes"] or 0) > 0
             and d["mean"] is not None
             and (d["start_season"] or {}).get("year") is not None]
    y = np.array([d["my_score"] for d in shows], dtype=float)
    cols = make_columns(shows)
    X = build_matrix(shows, cols, {})
    print(X.shape)
    return X, y, cols

def split_cross_val(X, y):
    #Standerizes the data and runs a dummy baseline
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    baseline = cross_val_score(DummyRegressor(), X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    base_mae = -baseline.mean()
    print("baseline CV MAE:", base_mae)
    return X_train, X_test, y_train, y_test, cv, base_mae
    

