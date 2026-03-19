import pandas as pd

df = pd.read_csv('ckd_cleaned.csv')
print("Actual column names:")
print(df.columns.tolist())
df.columns = df.columns.str.strip()  # Removes leading/trailing spaces
