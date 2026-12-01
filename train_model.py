from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Resolve paths relative to this script
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "group 6 machine learning data.csv.xls"
if not DATA_PATH.exists():
    DATA_PATH = BASE_DIR / "group 6 machine learning data.csv.xls"
MODEL_PATH = BASE_DIR / "model.joblib"

# Load the dataset
data = pd.read_csv(DATA_PATH)

# Examine dataset structure (Role 2: Data Manager)
print(data.head())
print("\nColumns:", data.columns.tolist())
print("Shape:", data.shape)
print("\nDataset Information:")
print(data.info())
print("\nMissing Values:")
print(data.isnull().sum())
print("\nDuplicate Records (Raw):", data.duplicated().sum())
print("\nDataset Statistics:")
print(data.describe())

# Clean the dataset (Role 3: Data Cleaning)
data = data.dropna(subset=["Distance in km"]).copy()

text_columns = ["Vehicle", "Weather", "Location", "Zone"]
for column in text_columns:
    data[column] = data[column].astype(str).str.strip().str.title()

duplicates_after_clean = data.duplicated().sum()
data = data.drop_duplicates().reset_index(drop=True)

# Rename the delivery time column (values are in minutes, not km)
data = data.rename(columns={"Timetaken in km": "Time Taken (minutes)"})

print("\nCleaned Dataset:")
print(data.head())
print("\nNew Dataset Shape:", data.shape)
print("Duplicates Removed After Cleaning:", duplicates_after_clean)
print("\nMissing Values After Cleaning:")
print(data.isnull().sum())

# Feature Engineering (Role 5: Feature Engineer)
X = data[["Vehicle", "Weather", "Location", "Zone", "Distance in km"]]
y = data["Time Taken (minutes)"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# Split the dataset into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

categorical_columns = ["Vehicle", "Weather", "Location", "Zone"]
numerical_columns = ["Distance in km"]

# Encode categorical variables and pass numerical column through
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("numerical", "passthrough", numerical_columns),
    ]
)
print("\nData preprocessing setup completed.")

# Build and train the ML pipeline (Role 6: ML Developer)
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, random_state=42)),
    ]
)

model.fit(X_train, y_train)
print("\nModel training completed successfully!")

# Evaluate the model (Role 7: Model Evaluator)
predictions = model.predict(X_test)

print("\nActual vs Predicted Delivery Times (First 10 Test Samples):")
for actual, predicted in zip(y_test.head(10), predictions[:10]):
    print(f"Actual: {actual} minutes | Predicted: {predicted:.2f} minutes")

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\nMODEL EVALUATION")
print(f"Mean Absolute Error (MAE):      {mae:.2f} minutes")
print(f"Mean Squared Error (MSE):       {mse:.2f} minutes²")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} minutes")
print(f"R² Score:                       {r2:.3f}")

# Save the trained model in the project folder
joblib.dump(model, MODEL_PATH)
if MODEL_PATH.exists():
    print(f"\nTrained model saved successfully at: {MODEL_PATH}")
else:
    print("\nError: Model file was not created.")