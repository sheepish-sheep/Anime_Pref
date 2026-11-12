from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.dummy import DummyRegressor

from sklearn.model_selection import cross_validate
ROOT = Path(__file__).resolve().parents[0]
import sys
sys.path.append(str(ROOT))
from plot_helpers import pred_vs_actual, top_coefs, cv_curve, coef_path, model_comparison
JSON_PATH = ROOT / "Data" / "cleaned_anime.json"

def run_Any_Model(fun: function):
    X, y = clean_Data_Helper()
    cv = split_Cross_Val(X, y)
    fun(X, y, cv)


def clean_Data_Helper() -> tuple[dataframe, dataframe]:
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
    return X, y

def split_Cross_Val(X, y):
    #Standerizes the data and applies linear regression 
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    #Cross val scores:
    #  
    #Dummy Baseline
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    dummy = DummyRegressor() 
    baseline = cross_val_score(dummy, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    print("baseline CV MAE: ", -baseline.mean())
    return cv
    


    '''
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