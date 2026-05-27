import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("sgd_placement_model.pkl")
scaler = joblib.load("scaler.pkl")

# Title
st.title("Student Placement Prediction System")

st.write("Enter Student Details")

# Inputs
cgpa = st.number_input("CGPA", 0.0, 10.0, 7.5)
internships = st.number_input("Internships", 0, 10, 1)
projects = st.number_input("Projects", 0, 20, 2)
certifications = st.number_input("Certifications", 0, 20, 1)
aptitude = st.number_input("Aptitude Score", 0, 100, 70)
softskills = st.number_input("Soft Skills Rating", 0.0, 5.0, 3.5)

extra = st.selectbox(
    "Extracurricular Activities",
    ["No", "Yes"]
)

training = st.selectbox(
    "Placement Training",
    ["No", "Yes"]
)

ssc = st.number_input("SSC Marks", 0, 100, 80)
hsc = st.number_input("HSC Marks", 0, 100, 75)

# Convert Yes/No
extra_value = 1 if extra == "Yes" else 0
training_value = 1 if training == "Yes" else 0

# Predict Button
if st.button("Predict"):

    data = np.array([[
        cgpa,
        internships,
        projects,
        certifications,
        aptitude,
        softskills,
        extra_value,
        training_value,
        ssc,
        hsc
    ]])

    # Scale data
    data = scaler.transform(data)

    # Prediction
    prediction = model.predict(data)

    if prediction[0] == 1:
        st.success("Student Will Be Placed")
    else:
        st.error("Student Will NOT Be Placed")