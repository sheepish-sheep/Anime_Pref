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
from sklearn.neighbors import KNeighborsRegressor


ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.append(str(ROOT))
from plot_helpers import pred_vs_actual, top_coefs, cv_curve, coef_path, model_comparison
JSON_PATH = ROOT / "Data" / "cleaned_anime.json"

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)
    raw_num = np.array([[d["my_score"], d["episodes"], d["mean"], (d.get("start_season") or {}).get("year"), d["popularity"], 
        np.log1p(d["num_list_users"]), np.log1p(d["num_scoring_users"]), d["avg_ep_duration"] / 60] for d in data], dtype=float)

data_matrix = np.hstack([raw_num])

# Make the Matrix
print(data_matrix.shape)
cols = (["my_score", "episodes", "mean", "year",
         "popularity", "log_members", "log_scorers", "ep_minutes"])
dataframe = pd.DataFrame(data_matrix, columns=cols)
dataframe = dataframe.dropna()
print(dataframe.head())

# Clean away dead shows with no scores
dataframe = dataframe[(dataframe["my_score"] > 0) & (dataframe["episodes"] > 0)]
print(dataframe.shape)
y = dataframe["my_score"].to_numpy()
X = dataframe.drop(columns="my_score").to_numpy()

#Standerizes the data and applies k neareast neighbors  
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

#Cross val scores:
#  
#Dummy Baseline
cv = KFold(n_splits=5, shuffle=True, random_state=0)
dummy = DummyRegressor() 
baseline = cross_val_score(dummy, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
print("baseline CV MAE: ", -baseline.mean())

#Find best k value 
k_values = [1, 3, 5, 7, 11, 15, 21, 31, 51]
results = []
for items in k_values:
    p_value = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=items, weights="distance"))
    temp_score = cross_val_score(p_value, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
    results.append((items, -temp_score.mean(), temp_score.std()))
    print(f"k={items:.4f}  CV MAE={-temp_score.mean():.3f} +- {temp_score.std():.3f} ")

best_k = min(results, key=lambda r: r[1])[0]
print("best k:", best_k)
pipe = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=best_k, weights="distance"))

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
            param_name="k", baseline=-baseline.mean(), reference=0.664)
