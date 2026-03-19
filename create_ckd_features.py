import pickle

# List of input features used in your CKD (Chronic Kidney Disease) model
ckd_features = [
    'age',
    'blood_pressure',
    'specific_gravity',
    'albumin',
    'sugar',
    'red_blood_cells',
    'pus_cell',
    'pus_cell_clumps',
    'bacteria',
    'blood_glucose_random',
    'blood_urea',
    'serum_creatinine',
    'sodium',
    'potassium',
    'hemoglobin',
    'packed_cell_volume',
    'white_blood_cell_count',
    'red_blood_cell_count',
    'hypertension',
    'diabetes_mellitus',
    'coronary_artery_disease',
    'appetite',
    'pedal_edema',
    'anemia'
]

# Save to a .pkl file
with open('ckd_features.pkl', 'wb') as f:
    pickle.dump(ckd_features, f)

print("✅ ckd_features.pkl created successfully!")
