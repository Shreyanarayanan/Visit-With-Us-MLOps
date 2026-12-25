"""Clean the data and save stratified train and test splits."""
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_project/data/tourism.csv")
print("Raw shape:", df.shape)

# Identifiers and the exported row index carry no predictive signal
df = df.drop(columns=["Unnamed: 0", "CustomerID"], errors="ignore")

# Fix inconsistent category labels
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

# Remove duplicates before splitting, so the same record cannot be in both sets
before = len(df)
df = df.drop_duplicates()
print("Duplicates removed:", before - len(df))
print("Clean shape:", df.shape)

train, test = train_test_split(df, test_size=0.2, stratify=df["ProdTaken"], random_state=42)
train.to_csv("tourism_project/data/train.csv", index=False)
test.to_csv("tourism_project/data/test.csv", index=False)
print("Train:", train.shape, "Test:", test.shape)
