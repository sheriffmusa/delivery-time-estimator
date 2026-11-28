import pandas as pd

# Load the dataset
df = pd.read_csv("data/group 6 machine learning data.csv.xls")

# Display the first 5 rows
print("\nFIRST 5 ROWS:")
print(df.head())

# Display dataset information
print("\nDATASET INFORMATION:")
print(df.info())

# Display number of rows and columns
print("\nDATASET SHAPE:")
print(df.shape)

# Check for missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Display column names
print("\nCOLUMN NAMES:")
print(df.columns)