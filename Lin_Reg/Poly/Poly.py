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

from sklearn.linear_model import Lasso
from sklearn.model_selection import cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import PolynomialFeatures

num_idx = list(range(7))   # the 7 numeric columns

poly_cut = ColumnTransformer(
    [("poly", PolynomialFeatures(2, include_bias=False), num_idx)], remainder="passthrough",)

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.append(str(ROOT))
from plot_helpers import pred_vs_actual, top_coefs, cv_curve, coef_path, model_comparison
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

#Find best alpha value 
log_space_val = np.logspace(-4, 0, 13)
results = []
for items in log_space_val:
    p_value = make_pipeline(poly_cut, StandardScaler(), Lasso(alpha=items, max_iter=50000))
    temp_score = cross_val_score(p_value, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    p_value.fit(X_train, y_train)
    nz = (p_value[-1].coef_ != 0).sum()
    results.append((items, -temp_score.mean(), temp_score.std(), nz))
    print(f"alpha={items:.4f}  CV MAE={-temp_score.mean():.3f} +- {temp_score.std():.3f}  nonzero={nz}")

best_alpha = min(results, key=lambda r: r[1])[0]
print("best alpha:", best_alpha)
pipe = make_pipeline(poly_cut, StandardScaler(), Lasso(alpha=best_alpha, max_iter=50000))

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
coefs = pd.Series(pipe[-1].coef_, index=pipe[0].get_feature_names_out())
top = coefs.sort_values(key=abs, ascending=False).head(10)
print(top)
print("intercept:", pipe[-1].intercept_)

#Actual
raw = pd.Series(pipe[-1].coef_ / pipe[1].scale_, index=pipe[0].get_feature_names_out())
print(raw.sort_values(key=abs, ascending=False).head(10))


print("kept:", (coefs != 0).sum(), "of", len(coefs))
print(coefs[coefs != 0].sort_values(key=abs, ascending=False))




import re

orig = list(cols[1:])
num_names = [orig[i] for i in num_idx] 

def readable(name):
    if name.startswith("poly__"):
        return re.sub(r"x(\d+)", lambda m: num_names[int(m.group(1))], name[len("poly__"):])
    if name.startswith("remainder__x"):
        return orig[int(name[len("remainder__x"):])]
    return name
feat_names = [readable(n) for n in pipe[0].get_feature_names_out()]

#graphs
pred_vs_actual(y_test, y_pred)
cv_curve([r[0] for r in results], [r[1] for r in results], [r[2] for r in results], 
            baseline=-baseline.mean(), reference=0.664)
coef_path(pipe, X_train, y_train, log_space_val, cols[1:])
coefs_names = pd.Series(pipe[-1].coef_, index=feat_names)
top_coefs(coefs_names)



import matplotlib.pyplot as plt
x = dataframe["mean"].to_numpy()
y_all = dataframe["my_score"].to_numpy()
# fits on mean alone, just for the picture
lin = np.polyfit(x, y_all, 1)
quad = np.polyfit(x, y_all, 2)
xs = np.linspace(x.min(), x.max(), 200)
jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(y_all))  # spread out stacked integer scores
plt.figure(figsize=(8, 5))
plt.scatter(x, y_all + jitter, alpha=0.4, s=15, label="shows")
plt.plot(xs, np.polyval(lin, xs), label="linear", linewidth=2)
plt.plot(xs, np.polyval(quad, xs), label="degree 2", linewidth=2)
plt.xlabel("MAL score (mean)")
plt.ylabel("my score")
plt.title("My score vs MAL score")
plt.legend()
plt.tight_layout()
out = Path(__file__).parent / "outputs"
out.mkdir(exist_ok=True)
plt.savefig(out / "score_vs_mal.png", dpi=150)
