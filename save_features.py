import joblib

# Features used during model training (excluding the target 'class')
feature_names = [
    'age', 'bp', 'sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba',
    'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wbcc',
    'rbcc', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane'
]

joblib.dump(feature_names, "feature_names.pkl")
print("✅ feature_names.pkl saved successfully.")

