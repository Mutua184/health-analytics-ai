import pandas as pd

def load_and_check_data():
    # Load the dataset
    data = pd.read_csv("survey_lung_cancer.csv")
    
    print("\n=== Data Overview ===")
    print(f"Total records: {len(data)}")
    
    print("\n=== Column Data Types ===")
    print(data.dtypes)
    
    print("\n=== Missing Values ===")
    print(data.isna().sum())
    
    print("\n=== Sample Records ===")
    print(data.head())

if __name__ == "__main__":
    load_and_check_data()