import streamlit as st
import pandas as pd
import pickle
import base64

# Load model safely
def safe_load_pickle(file_path):
    try:
        with open(file_path, "rb") as file:
            return pickle.load(file)
    except Exception as e:
        st.warning(f"❌ Failed to load {file_path}: {e}")
        return None

# Load all models
def load_models():
    models = {
        'Kidney Disease': {},
        'Diabetes': {},
        'Lung Cancer': {},
    }

    # Load kidney bundle
    ckd_bundle = safe_load_pickle("ckd_model.pkl")
    if ckd_bundle:
        models['Kidney Disease']['model'] = ckd_bundle.get('model')
        models['Kidney Disease']['scaler'] = ckd_bundle.get('scaler')
        models['Kidney Disease']['encoders'] = ckd_bundle.get('label_encoders')
        models['Kidney Disease']['features'] = ckd_bundle.get('feature_names')

    # Load diabetes model
    models['Diabetes']['model'] = safe_load_pickle("diabetes_model.pkl")

    # Load lung model
    models['Lung Cancer']['model'] = safe_load_pickle("lung_model.pkl")

    return models

# Preprocess kidney inputs
def preprocess_kidney_inputs(inputs, encoders, scaler, features):
    df = pd.DataFrame([inputs])
    for col, le in encoders.items():
        df[col] = le.transform(df[col])
    df = df[features]
    df_scaled = scaler.transform(df)
    return df_scaled

# Predict disease
def predict_disease(disease_name, user_input, models):
    if disease_name == 'Kidney Disease':
        model = models[disease_name]['model']
        encoders = models[disease_name]['encoders']
        scaler = models[disease_name]['scaler']
        features = models[disease_name]['features']
        processed = preprocess_kidney_inputs(user_input, encoders, scaler, features)
        prediction = model.predict(processed)[0]
        return prediction

    elif disease_name == 'Diabetes':
        model = models[disease_name]['model']
        df = pd.DataFrame([user_input])
        prediction = model.predict(df)[0]
        return prediction

    elif disease_name == 'Lung Cancer':
        model = models[disease_name]['model']
        df = pd.DataFrame([user_input])
        prediction = model.predict(df)[0]
        return prediction

# Streamlit UI
def main():
    st.title("🩺 AI Health Assistant")
    st.sidebar.title("Select Health Condition")
    models = load_models()

    disease = st.sidebar.selectbox("Choose a condition:", list(models.keys()))

    st.subheader(f"{disease} Risk Checker")

    # Show input form per disease
    user_input = {}

    if disease == 'Kidney Disease':
        features = models[disease]['features']
        if not features:
            st.error("CKD model not loaded correctly.")
            return

        # Example input fields — customize as per your dataset
        user_input = {
            'age': st.number_input("Age", 0, 120),
            'bp': st.number_input("Blood Pressure", 0),
            'sg': st.number_input("Specific Gravity", 1.0, 2.0, step=0.01),
            'al': st.number_input("Albumin", 0),
            'su': st.number_input("Sugar", 0),
            'rbc': st.selectbox("Red Blood Cells", ['normal', 'abnormal']),
            'pc': st.selectbox("Pus Cell", ['normal', 'abnormal']),
            'pcc': st.selectbox("Pus Cell clumps", ['present', 'notpresent']),
            'ba': st.selectbox("Bacteria", ['present', 'notpresent']),
            'bgr': st.number_input("Blood Glucose Random", 0),
            'bu': st.number_input("Blood Urea", 0),
            'sc': st.number_input("Serum Creatinine", 0.0),
            'sod': st.number_input("Sodium", 0.0),
            'pot': st.number_input("Potassium", 0.0),
            'hemo': st.number_input("Hemoglobin", 0.0),
            'pcv': st.number_input("Packed Cell Volume", 0.0),
            'wbcc': st.number_input("WBC Count", 0.0),
            'rbcc': st.number_input("RBC Count", 0.0),
            'htn': st.selectbox("Hypertension", ['yes', 'no']),
            'dm': st.selectbox("Diabetes Mellitus", ['yes', 'no']),
            'cad': st.selectbox("Coronary Artery Disease", ['yes', 'no']),
            'appet': st.selectbox("Appetite", ['good', 'poor']),
            'pe': st.selectbox("Pedal Edema", ['yes', 'no']),
            'ane': st.selectbox("Anemia", ['yes', 'no']),
        }

    elif disease == 'Diabetes':
        user_input = {
            'Pregnancies': st.number_input("Pregnancies", 0),
            'Glucose': st.number_input("Glucose", 0),
            'BloodPressure': st.number_input("Blood Pressure", 0),
            'SkinThickness': st.number_input("Skin Thickness", 0),
            'Insulin': st.number_input("Insulin", 0),
            'BMI': st.number_input("BMI", 0.0),
            'DiabetesPedigreeFunction': st.number_input("Pedigree Function", 0.0),
            'Age': st.number_input("Age", 0),
        }

    elif disease == 'Lung Cancer':
        user_input = {
            'GENDER': st.selectbox("Gender", ['M', 'F']),
            'AGE': st.number_input("Age", 0),
            'SMOKING': st.selectbox("Smoking", ['YES', 'NO']),
            'YELLOW_FINGERS': st.selectbox("Yellow Fingers", ['YES', 'NO']),
            'ANXIETY': st.selectbox("Anxiety", ['YES', 'NO']),
            'PEER_PRESSURE': st.selectbox("Peer Pressure", ['YES', 'NO']),
            'CHRONIC DISEASE': st.selectbox("Chronic Disease", ['YES', 'NO']),
            'FATIGUE ': st.selectbox("Fatigue", ['YES', 'NO']),
            'ALLERGY ': st.selectbox("Allergy", ['YES', 'NO']),
            'WHEEZING': st.selectbox("Wheezing", ['YES', 'NO']),
            'ALCOHOL CONSUMING': st.selectbox("Alcohol", ['YES', 'NO']),
            'COUGHING': st.selectbox("Coughing", ['YES', 'NO']),
            'SHORTNESS OF BREATH': st.selectbox("Shortness of Breath", ['YES', 'NO']),
            'SWALLOWING DIFFICULTY': st.selectbox("Swallowing Difficulty", ['YES', 'NO']),
            'CHEST PAIN': st.selectbox("Chest Pain", ['YES', 'NO']),
        }

    if st.button("🔍 Predict"):
        prediction = predict_disease(disease, user_input, models)
        if prediction in [1, 'ckd', 'positive', 'yes']:
            st.error(f"⚠️ High risk of {disease}. Please consult a doctor.")
        else:
            st.success(f"✅ Low risk of {disease}. Keep maintaining a healthy lifestyle.")

if __name__ == "__main__":
    main()



