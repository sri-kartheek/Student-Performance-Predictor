import streamlit as st
import joblib
import pandas as pd

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# ----------------------------
# Load Model
# ----------------------------
model = joblib.load("model/student_model.pkl")

# ----------------------------
# Title
# ----------------------------
st.title("🎓 Student Performance Predictor")

st.markdown(
    "Predict a student's **Math Score** using demographic and academic information."
)

st.divider()

# ----------------------------
# Input Section
# ----------------------------

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["female", "male"])

    race = st.selectbox(
        "Race / Ethnicity",
        ["group A", "group B", "group C", "group D", "group E"]
    )

    lunch = st.selectbox(
        "Lunch",
        ["free/reduced", "standard"]
    )

with col2:

    parent = st.selectbox(
        "Parental Education",
        [
            "associate's degree",
            "bachelor's degree",
            "high school",
            "master's degree",
            "some college",
            "some high school"
        ]
    )

    prep = st.selectbox(
        "Test Preparation",
        ["completed", "none"]
    )

reading = st.slider("Reading Score", 0, 100, 70)

writing = st.slider("Writing Score", 0, 100, 70)

# ----------------------------
# Encoding
# ----------------------------

gender_map = {
    "female": 0,
    "male": 1
}

race_map = {
    "group A": 0,
    "group B": 1,
    "group C": 2,
    "group D": 3,
    "group E": 4
}

parent_map = {
    "associate's degree": 0,
    "bachelor's degree": 1,
    "high school": 2,
    "master's degree": 3,
    "some college": 4,
    "some high school": 5
}

lunch_map = {
    "free/reduced": 0,
    "standard": 1
}

prep_map = {
    "completed": 0,
    "none": 1
}

# ----------------------------
# Prediction
# ----------------------------

if st.button("Predict Math Score", use_container_width=True):

    input_data = pd.DataFrame([[
        gender_map[gender],
        race_map[race],
        parent_map[parent],
        lunch_map[lunch],
        prep_map[prep],
        reading,
        writing
    ]])

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed!")

    st.metric(
        label="Predicted Math Score",
        value=f"{prediction:.2f}"
    )

st.divider()

st.caption("Built with ❤️ using Python, Scikit-learn and Streamlit")