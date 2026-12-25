"""Validate the raw dataset and print a summary. Exits with an error if columns are missing."""
import sys
import pandas as pd

PATH = "tourism_project/data/tourism.csv"
EXPECTED = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "DurationOfPitch",
    "Occupation", "Gender", "NumberOfPersonVisiting", "NumberOfFollowups", "ProductPitched",
    "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips", "Passport",
    "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]

df = pd.read_csv(PATH)
missing = sorted(set(EXPECTED) - set(df.columns))
if missing:
    sys.exit(f"Validation failed. Missing columns: {missing}")

print("Validation passed: all expected columns are present.")
print(f"Rows: {df.shape[0]}, columns: {df.shape[1]}")
print(f"Missing values: {int(df.isna().sum().sum())}")
print("Target distribution:", df["ProdTaken"].value_counts().to_dict())
print(pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(), "unique": df.nunique()}))
