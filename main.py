import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('wine_quality_model.joblib')
scaler = joblib.load('scaler.joblib')

st.title("Wine Quality Predictor 🍷")
st.write("Enter chemical attributes to predict it's quality.")
st.subheader("Sample Wine Attributes")

def user_input_features():

    col1, col2, col3 = st.columns(3)

    with col1:
        fixed_acidity = st.number_input('Fixed Acidity', min_value=4.5, max_value=8.5)
        volatile_acidity = st.number_input('Volatile Acidity', min_value=0.13, max_value=1.88)
        citric_acid = st.number_input('Citric Acid', min_value=0.0, max_value=1.0)
        residual_sugar = st.number_input('Residual Sugar', min_value=0.9, max_value=15.5)

    with col2:
        chlorides = st.number_input('Chlorides', min_value=0.003, max_value=0.1)
        free_sulfur_dioxide = st.number_input('Free Sulfur Dioxide', min_value=1.0, max_value=72.0)
        total_sulfur_dioxide = st.number_input('Total Sulfur Dioxide', min_value=6.0, max_value=289.0)
        density = st.number_input('Density', min_value=0.98, max_value=1.04)
    
    with col3:
        pH = st.number_input('pH', min_value=3.4, max_value=3.8)
        sulphates = st.number_input('Sulphates', min_value=0.4, max_value=0.6)
        alcohol = st.number_input('Alcohol', min_value=8.0, max_value=15.0)

    data = {
        'fixed acidity': fixed_acidity,
        'volatile acidity': volatile_acidity,
        'citric acid': citric_acid,
        'residual sugar': residual_sugar,
        'chlorides': chlorides,
        'free sulfur dioxide': free_sulfur_dioxide,
        'total sulfur dioxide': total_sulfur_dioxide,
        'density': density,
        'pH': pH,
        'sulphates': sulphates,
        'alcohol': alcohol
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

if st.button('Predict'):
    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)
    prediction_proba = model.predict_proba(scaled_input)
    st.success('Good Quality' if prediction[0] == 1 else 'Not Good Quality')

    st.subheader('Confidence Score')
    st.write(f"{np.max(prediction_proba)*100:.2f}%")