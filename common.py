from pathlib import Path
from collections.abc import Callable
import json
import numpy as np
import pandas as pd

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parent
JSON_PATH = ROOT / "Data" / "cleaned_anime.json"

def run_any_model(fun: Callable):
    X, y, cols = clean_data_helper()
    X_train, X_test, y_train, y_test, cv, base_mae = split_cross_val(X, y)
    return fun(X_train, X_test, y_train, y_test, cv, base_mae, cols)


def clean_data_helper():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
        raw_num = np.array([[d["my_score"], d["episodes"], d["mean"], (d.get("start_season") or {}).get("year"), d["popularity"], 
            np.log1p(d["num_list_users"]), np.log1p(d["num_scoring_users"]), d["avg_ep_duration"] / 60] for d in data], dtype=float)
    source_mlb = MultiLabelBinarizer()
    sources = source_mlb.fit_transform([[d.get("source") or "unknown"] for d in data])
    media_type_mlb = MultiLabelBinarizer()
    media_types = media_type_mlb.fit_transform([[d.get("media_type") or "unknown"] for d in data])
    rating_mlb = MultiLabelBinarizer()
    ratings = rating_mlb.fit_transform([[d.get("rating") or "unknown"] for d in data])
    genre_mlb = MultiLabelBinarizer()
    genres = genre_mlb.fit_transform([d["genres"] for d in data])
    studio_mlb = MultiLabelBinarizer()
    studios = studio_mlb.fit_transform([d["studios"] for d in data])
    data_matrix = np.hstack([raw_num, genres, studios, sources, media_types, ratings])
    # Make the Matrix
    print(data_matrix.shape)
    cols = (["my_score", "episodes", "mean", "year",
            "popularity", "log_members", "log_scorers", "ep_minutes"]
            + list(genre_mlb.classes_)
            + list(studio_mlb.classes_)
            + ["src_" + c for c in source_mlb.classes_]
            + ["type_" + c for c in media_type_mlb.classes_]
            + ["rating_" + c for c in rating_mlb.classes_])
    dataframe = pd.DataFrame(data_matrix, columns=cols)
    dataframe = dataframe.dropna()
    print(dataframe.head())
    # Clean away dead shows with no scores
    dataframe = dataframe[(dataframe["my_score"] > 0) & (dataframe["episodes"] > 0)]
    print(dataframe.shape)
    y = dataframe["my_score"].to_numpy()
    X = dataframe.drop(columns="my_score").to_numpy()
    return X, y, cols

def split_cross_val(X, y):
    #Standerizes the data and runs a dummy baseline
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    baseline = cross_val_score(DummyRegressor(), X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    base_mae = -baseline.mean()
    print("baseline CV MAE:", base_mae)
    return X_train, X_test, y_train, y_test, cv, base_mae
    


    '''
    match name:
        case "Forest":
            return 
        case "kNN":
            return 
        case "Elastic":  # Match multiple values using |
            return 
        case "Lasso":
            return
        case "Poly"
            return
        case "Lin"
            return
        case "Ridge":
            return
        case "Log":
            return 
        case "SVC"
            return
        case "Tree":
            return 
        case _:
            return "Unknown Status"
    '''