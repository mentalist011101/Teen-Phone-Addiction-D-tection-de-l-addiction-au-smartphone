
import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Charger le modèle
pipeline = joblib.load("models/addiction_model.pkl")

st.title("Prédiction du niveau d'addiction au smartphone")

# --- Inputs utilisateur principaux (entiers) ---
Age = st.number_input("Age", min_value=10, max_value=25, value=15)
Gender = st.selectbox("Gender", ["Male", "Female", "Other"])
School_Grade = st.selectbox("School Grade", ["7th","8th","9th","10th","11th","12th"])
Daily_Usage_Hours = st.slider("Daily Usage Hours", 0, 15, 5)
Sleep_Hours = st.slider("Sleep Hours", 0, 12, 7)
Phone_Checks_Per_Day = st.slider("Phone Checks Per Day", 0, 200, 50)
Apps_Used_Daily = st.slider("Apps Used Daily", 0, 50, 10)
Time_on_Social_Media = st.slider("Time on Social Media (hrs)", 0, 10, 2)
Time_on_Gaming = st.slider("Time on Gaming (hrs)", 0, 10, 1)
Time_on_Education = st.slider("Time on Education (hrs)", 0, 10, 1)
Phone_Usage_Purpose = st.selectbox("Phone Usage Purpose", ["Browsing", "Gaming", "Social Media", "Education"])

# --- Création dict d'entrée ---
input_dict = {
    "Age": Age,
    "Gender": Gender,
    "School_Grade": School_Grade,
    "Daily_Usage_Hours": Daily_Usage_Hours,
    "Sleep_Hours": Sleep_Hours,
    "Phone_Checks_Per_Day": Phone_Checks_Per_Day,
    "Apps_Used_Daily": Apps_Used_Daily,
    "Time_on_Social_Media": Time_on_Social_Media,
    "Time_on_Gaming": Time_on_Gaming,
    "Time_on_Education": Time_on_Education,
    "Phone_Usage_Purpose": Phone_Usage_Purpose,
    "Location": "Unknown"  # valeur par défaut pour le pipeline
}

# --- Colonnes numériques restantes avec valeurs par défaut ---
missing_numeric_cols = [
    'Screen_Time_Before_Bed', 'Depression_Level', 'Parental_Control', 'Weekend_Usage_Hours',
    'Social_Interactions', 'Exercise_Hours', 'Self_Esteem', 'Family_Communication', 
    'Anxiety_Level', 'Academic_Performance'
]

for col in missing_numeric_cols:
    input_dict[col] = 0  # valeur entière par défaut

# --- Prédiction ---
if st.button("Prédire le niveau d'addiction"):
    X_new = pd.DataFrame([input_dict])
    pred = pipeline.predict(X_new)[0]
    # Limiter la prédiction entre 0 et 10 et convertir en entier
    pred = int(np.clip(round(pred), 0, 10))
    st.success(f"Niveau d'addiction prédit: {pred} / 10")
