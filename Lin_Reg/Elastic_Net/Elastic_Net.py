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

from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import cross_validate


ROOT = Path(__file__).resolve().parents[2]
JSON_PATH = ROOT / "Data" / "cleaned_anime.json"

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)
    raw_num = np.array([[d["my_score"], d["episodes"], d["mean"], d["start_season"]["year"], d["popularity"], 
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

#Standerizes the data and applies linear regression 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

#Cross val scores:
#  
#Dummy Baseline
cv = KFold(n_splits=5, shuffle=True, random_state=0)
dummy = DummyRegressor() 
baseline = cross_val_score(dummy, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
print("baseline CV MAE: ", -baseline.mean())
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





