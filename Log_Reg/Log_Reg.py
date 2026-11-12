from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error, ConfusionMatrixDisplay
from sklearn.dummy import DummyClassifier


ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.append(str(ROOT))
from plot_helpers import pred_vs_actual, top_coefs, cv_curve, coef_path, model_comparison
JSON_PATH = ROOT / "Data" / "cleaned_anime.json"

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

# without at least 5 or more shows in a rating we cannot predict shows to be that rating thus they are added to 
# the score one above it
counts = dataframe["my_score"].value_counts().sort_index()
cutoff = counts[counts.cumsum() >= 5].index[0]
y = dataframe["my_score"].clip(lower=cutoff).astype(int).to_numpy()
X = dataframe.drop(columns="my_score").to_numpy()
print(pd.Series(y).value_counts().sort_index())

#Standerizes the data 
counts_y = pd.Series(y).value_counts()
strat = y if counts_y.min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=strat)

#Cross val scores:
#  
#Dummy Baseline
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
dummy = DummyClassifier(strategy="most_frequent") 
baseline = cross_validate(dummy, X_train, y_train, cv=cv, scoring=["accuracy", "neg_mean_absolute_error"], n_jobs=-1)
print("baseline CV accuracy:", baseline["test_accuracy"].mean())
print("baseline CV MAE:", -baseline["test_neg_mean_absolute_error"].mean())


#Find best alpha value 
log_space_val = np.logspace(-3, 2, 11)
results = []
for items in log_space_val:
    p_value = make_pipeline(StandardScaler(), LogisticRegression(C=items, l1_ratio=1, solver="saga", max_iter=5000))
    temp_score = cross_val_score(p_value, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    results.append((items, -temp_score.mean(), temp_score.std()))
    print(f"C={items:.4f}  CV MAE={-temp_score.mean():.3f} +- {temp_score.std():.3f}")

best_c = min(results, key=lambda r: r[1])[0]
print("best c:", best_c)
pipe = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, l1_ratio=1, solver="saga", max_iter=5000))


#
#Actual Cross Val
res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1_weighted", "neg_mean_absolute_error"], n_jobs=-1)
mae = -res["test_neg_mean_absolute_error"]
f1 = res["test_f1_weighted"]
ac = res["test_accuracy"]
print("fold MAEs:", mae)
print("CV MAE:", mae.mean(), "+-", mae.std())
print("CV F1: ", f1.mean(), "+-", f1.std())
print("CV AC: ", ac.mean(), "+-", ac.std())


#Train final model and print results 
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
prob = pipe.predict_proba(X_test)
expected = prob @ pipe[-1].classes_
print("expected-score MAE:", mean_absolute_error(y_test, expected))
print("Test MAE: ", mean_absolute_error(y_test, y_pred))
print("Test R2: ", r2_score(y_test, y_pred))

#Weights
coefs = pd.DataFrame(pipe[-1].coef_, index=pipe[-1].classes_, columns=cols[1:])
top_class = pipe[-1].classes_[-1]
print(coefs.loc[top_class].sort_values(key=abs, ascending=False).head(10))
print("intercept:", pipe[-1].intercept_)


#Actual
raw = coefs / pipe[0].scale_
print(raw.loc[top_class].sort_values(key=abs, ascending=False).head(10))

print("kept:", (coefs != 0).any().sum(), "of", coefs.shape[1])
top_row = coefs.loc[top_class]
print(top_row[top_row != 0].sort_values(key=abs, ascending=False)) 


ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.show()


#graphs
pred_vs_actual(y_test, expected)
cv_curve([r[0] for r in results], [r[1] for r in results], [r[2] for r in results],
        param_name="C", baseline=-baseline["test_neg_mean_absolute_error"].mean(), reference=0.664, reference_label="Lasso")
top_coefs(coefs.loc[top_class], title=f"Weights pushing toward a {top_class}")