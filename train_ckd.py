import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def train_ckd_model():
    # 1. Load data
    df = pd.read_csv("ckd_dataset.csv")
    print("✅ Data loaded. Shape:", df.shape)
    
    # 2. Preprocess
    # Handle missing values
    df = df.dropna()
    
    # Encode categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # 3. Prepare features
    X = df.drop('class', axis=1)
    y = df['class']
    feature_names = X.columns.tolist()
    
    # 4. Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # 5. Save artifacts
    artifacts = {
        'model': model,
        'scaler': scaler,
        'feature_names': feature_names,
        'label_encoders': label_encoders
    }
    
    joblib.dump(artifacts, 'ckd_model.joblib', protocol=4)
    print("✅ CKD model saved as ckd_model.joblib")
    print("📦 Contains: model, scaler, feature names, and label encoders")

if __name__ == "__main__":
    train_ckd_model()