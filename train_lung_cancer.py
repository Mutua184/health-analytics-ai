import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def train_and_save_model():
    # 1. Load data
    df = pd.read_csv("survey_lung_cancer.csv")
    
    # 2. Preprocess
    df['LUNG_CANCER'] = df['LUNG_CANCER'].map({'YES': 1, 'NO': 0})
    df['GENDER'] = df['GENDER'].map({'MALE': 1, 'FEMALE': 0})
    
    # Convert other Yes/No to 1/0
    yes_no_cols = [col for col in df.columns if col not in ['GENDER', 'AGE', 'LUNG_CANCER']]
    df[yes_no_cols] = df[yes_no_cols].replace({'YES': 1, 'NO': 0})
    
    # 3. Prepare features
    X = df.drop('LUNG_CANCER', axis=1)
    y = df['LUNG_CANCER']
    feature_names = X.columns.tolist()
    
    # 4. Handle imbalance
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    
    # 5. Train model
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_res, y_res)
    
    # 6. Save ALL required files
    joblib.dump(model, 'lung_cancer_model.joblib')
    joblib.dump(feature_names, 'lung_cancer_features.joblib')
    
    print("✅ Training complete! Saved:")
    print("- lung_cancer_model.joblib")
    print("- lung_cancer_features.joblib")

if __name__ == "__main__":
    train_and_save_model()