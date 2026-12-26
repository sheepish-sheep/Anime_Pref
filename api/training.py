from datetime import datetime

import numpy as np
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from api.features import NUMERIC, build_matrix, clean_item, make_columns
from api.mal import fetch_user_list
from api.store import clear_cache, list_hash, load_meta, save_meta, save_model

CV = KFold(n_splits=5, shuffle=True, random_state=0)
KEEP = ["completed", "watching"]

MODELS = {
    "lasso": ("Lasso", make_pipeline(StandardScaler(), LassoCV(cv=CV, max_iter=10000))),
    "ridge": ("Ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))),
    "elastic_net": ("Elastic Net", make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.5, 0.7, 0.9], cv=CV, max_iter=10000))),
    "knn": ("kNN", make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15, weights="distance"))),
    "tree": ("Decision Tree", DecisionTreeRegressor(max_depth=4, min_samples_leaf=10, random_state=0)),
    "forest": ("Random Forest", RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.33, n_jobs=-1, random_state=0)),
    "svr": ("SVR", make_pipeline(StandardScaler(), SVR(C=1, epsilon=0.3))),
    "mlp": ("MLP", TransformedTargetRegressor(make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32,), alpha=1, early_stopping=True,
            max_iter=2000, random_state=0)),transformer=StandardScaler())),
}

def load_training_data(items):
    shows = []
    for i in items:
        if i["list_status"]["status"] in KEEP:
            show = clean_item(i["node"])
            show["my_score"] = i["list_status"]["score"]
            show["status"] = i["list_status"]["status"]
            shows.append(show)
    shows = [d for d in shows if d["my_score"] > 0
            and (d["episodes"] or 0) > 0 and d["mean"] is not None
            and (d["start_season"] or {}).get("year") is not None]
    y = np.array([d["my_score"] for d in shows], dtype=float)
    cols = make_columns(shows)
    X = build_matrix(shows, cols, {})
    medians = np.median(X[:, :len(NUMERIC)], axis=0)
    fill = dict(zip(NUMERIC, medians))
    return X, y, cols, fill


def train_user(username, items):
    X, y, cols, fill = load_training_data(items)
    if len(y) < 50:
        raise ValueError("Not enough scored shows to train on")
    results = {}
    for model_id, (name, model) in MODELS.items():
        pipe = clone(model)
        res = cross_validate(pipe, X, y, cv=CV, scoring=["neg_mean_absolute_error", "r2"])
        pipe.fit(X, y)
        save_model(username, model_id, {"pipe": pipe, "cols": cols, "fill": fill})
        results[model_id] = { 
            "name": name,
            "mae": float(-res["test_neg_mean_absolute_error"].mean()),
            "r2": float(res["test_r2"].mean()),
        }
        print(name, results[model_id])
    save_meta(username, {"list_hash": list_hash(items), "trained_at": datetime.now().isoformat(), "n_shows": len(y), 
                "models": results})
    clear_cache(username)

def ensure_trained(username):
    items = fetch_user_list(username)
    meta = load_meta(username)
    if meta is not None and meta["list_hash"] == list_hash(items):
        print("already up to date")
        return
    train_user(username, items)