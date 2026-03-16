import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model/student_model.pkl")
label_encoders = joblib.load("model/label_encoders.pkl")

st.title("🎓 Student Performance Prediction App")

st.sidebar.header("Student Details")

def user_input():
    age = st.sidebar.slider("Age", 15, 30, 20)
    study_hours = st.sidebar.slider("Study Hours per Day", 0.0, 10.0, 2.5)
    sleep_hours = st.sidebar.slider("Sleep Hours", 3.0, 10.0, 7.0)
    social_media = st.sidebar.slider("Social Media Hours", 0.0, 10.0, 2.0)
    tutoring = st.sidebar.slider("Tutoring Hours", 0.0, 10.0, 2.0)

    gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])
    grade = st.sidebar.selectbox("Grade Level", ["12th", "1st Year", "2nd Year", "3rd Year"])
    uses_ai = st.sidebar.selectbox("Uses AI", [0, 1])

    data = {
        "age": age,
        "gender": gender,
        "grade_level": grade,
        "study_hours_per_day": study_hours,
        "uses_ai": uses_ai,
        "sleep_hours": sleep_hours,
        "social_media_hours": social_media,
        "tutoring_hours": tutoring
    }

    return pd.DataFrame([data])

input_df = user_input()

# Encode categorical values
for col, encoder in label_encoders.items():
    if col in input_df.columns:
        input_df[col] = encoder.transform(input_df[col].astype(str))

# Fill missing columns
model_features = model.feature_names_in_
for col in model_features:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[model_features]

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.success(f"✅ Student is likely to PASS (Confidence: {probability:.2f})")
    else:
        st.error(f"❌ Student is likely to FAIL (Confidence: {1-probability:.2f})")
