import json
import joblib
import sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

DATA_FILE = "group_6_cleaned_data.csv"      
FEATURES = ["Vehicle", "Weather", "Location", "Zone", "Distance in km"]
NUM_COLS = ["Distance in km"]
CAT_COLS = ["Vehicle", "Weather", "Location", "Zone"]
TARGET = "Timetaken in km"             

df = pd.read_csv(DATA_FILE)
X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), NUM_COLS),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("enc", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
])

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
}

best_name, best_pipe, best_r2 = None, None, -999
for name, reg in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", reg)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    r2 = r2_score(y_test, pred)
    print(f"{name}: MAE={mean_absolute_error(y_test, pred):.2f}  R2={r2:.3f}")
    if r2 > best_r2:
        best_name, best_pipe, best_r2 = name, pipe, r2


joblib.dump(best_pipe, "model.joblib")

info = {
    "model_name": best_name,
    "target": TARGET,
    "target_unit": "minutes",
    "input_columns": FEATURES,
    "categorical_options": {c: sorted(df[c].dropna().unique().tolist()) for c in CAT_COLS},
    "distance_range_km": [float(df["Distance in km"].min()), float(df["Distance in km"].max())],
    "test_size": 0.2,
    "random_state": 42,
    "sklearn_version": sklearn.__version__,
}
with open("model_info.json", "w") as f:
    json.dump(info, f, indent=2)

X_test.assign(**{TARGET: y_test}).to_csv("test_data.csv", index=False)
