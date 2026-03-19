import pandas as pd

# Load the saved dataset
df = pd.read_csv("datasets/chronic_kidney_disease.csv")

# Display the first few rows
print("\n📊 First 5 records:")
print(df.head())

# Display the shape (rows, columns)
print("\n🔢 Dataset shape (rows, columns):")
print(df.shape)
