import pickle

# List of input features used in your diabetes model
features = [
    'Pregnancies',
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigreeFunction',
    'Age'
]

# Save to a .pkl file
with open('diabetes_features.pkl', 'wb') as f:
    pickle.dump(features, f)

print("✅ diabetes_features.pkl created successfully!")
