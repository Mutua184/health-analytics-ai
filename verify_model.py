import joblib
import pandas as pd
import numpy as np

def verify_model():
    try:
        print("=== Model Verification ===")
        
        # 1. Load artifacts
        artifacts = joblib.load("ckd_model.joblib")
        print("\n✅ Model loaded successfully")
        print(f"Python version used for training: {artifacts['versions']['python']}")
        print(f"scikit-learn version used: {artifacts['versions']['sklearn']}")
        
        # 2. Verify components
        print("\nModel Components:")
        print(f"- Model type: {type(artifacts['model'])}")
        print(f"- Features expected ({len(artifacts['feature_names'])}): {artifacts['feature_names']}")
        
        # 3. Create PROPER test case with ALL 24 features
        test_case = {
            'age': 60,          # Numeric age
            'bp': 80,           # Blood pressure
            'sg': 1.020,        # Specific gravity
            'al': 1,            # Albumin
            'su': 0,            # Sugar
            'rbc': 1,           # Red blood cells (1=normal, 0=abnormal)
            'pc': 1,            # Pus cell (1=normal, 0=abnormal)
            'pcc': 0,           # Pus cell clumps
            'ba': 0,            # Bacteria
            'bgr': 120,         # Blood glucose random
            'bu': 50,           # Blood urea
            'sc': 1.2,          # Serum creatinine
            'sod': 140,         # Sodium
            'pot': 4.5,         # Potassium
            'hemo': 12.5,       # Hemoglobin
            'pcv': 40,          # Packed cell volume
            'wbcc': 8000,       # White blood cell count
            'rbcc': 4.5,        # Red blood cell count
            'htn': 1,           # Hypertension (1=yes, 0=no)
            'dm': 1,            # Diabetes mellitus (1=yes, 0=no)
            'cad': 0,           # Coronary artery disease
            'appet': 1,         # Appetite (1=good, 0=poor)
            'pe': 0,            # Pedal edema
            'ane': 0            # Anemia
        }
        
        # Convert to DataFrame with correct column order
        test_df = pd.DataFrame([test_case], columns=artifacts['feature_names'])
        
        # 4. Scale features and predict
        scaled_data = artifacts['scaler'].transform(test_df)
        prediction = artifacts['model'].predict(scaled_data)
        proba = artifacts['model'].predict_proba(scaled_data)
        
        print("\n🧪 Test Prediction Results:")
        print(f"Input features:\n{test_df.iloc[0]}")
        print(f"\nPredicted class: {prediction[0]} (0=healthy, 1=CKD)")
        print(f"Class probabilities: {proba[0].round(3)}")
        
    except Exception as e:
        print(f"\n❌ Verification failed: {str(e)}")

if __name__ == "__main__":
    verify_model()