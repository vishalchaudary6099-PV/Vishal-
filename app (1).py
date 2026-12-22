import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression

DATA_PATH = Path(__file__).parent / "student_data.csv"
FEATURES = ["Study_Hours", "Attendance", "Previous_Score", "Sleep_Hours"]

# Page title
st.title("🎓 Student Performance Prediction System")
st.write("Enter student details below to predict their final exam score.")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# Train the ML model
X = df[FEATURES]
y = df["Final_Score"]

model = LinearRegression()
model.fit(X, y)

# User input sliders
st.sidebar.header("Input Student Metrics")
study_hours = st.sidebar.slider("Daily Study Hours", 0.0, 12.0, 4.0)
attendance = st.sidebar.slider("Attendance (%)", 0, 100, 80)
previous_score = st.sidebar.slider("Previous Exam Score", 0, 100, 70)
sleep_hours = st.sidebar.slider("Daily Sleep Hours", 3.0, 12.0, 7.0)

# Predict button
if st.button("Predict Final Score"):
    input_data = pd.DataFrame(
        [[study_hours, attendance, previous_score, sleep_hours]],
        columns=FEATURES,
    )
    prediction = model.predict(input_data)[0]
    prediction = max(0.0, min(100.0, prediction))  # Clamp between 0 and 100

    st.success(f"### Predicted Final Score: {prediction:.2f} / 100")

# Show dataset preview
with st.expander("View Training Dataset"):
    st.dataframe(df)
