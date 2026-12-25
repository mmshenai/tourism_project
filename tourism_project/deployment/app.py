import os
import pandas as pd
import joblib
import streamlit as st

# Configure Streamlit page layout and title
st.set_page_config(page_title="Tourism Product Prediction", layout="centered")

st.title("🎒 Tourism Product Purchase Prediction")
st.write("Enter customer demographic and interaction details to predict if they will purchase the newly pitched product.")

# Define model load path relative to app.py location
model_path = os.path.join(os.path.dirname(__file__), "model.joblib")

@st.cache_resource
def load_model():
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model file not found at: {model_path}")
    return joblib.load(model_path)

try:
    model = load_model()
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# Sidebar/Form inputs for model features based on the dataset columns
# Columns: ['Age', 'TypeofContact', 'CityTier', 'DurationOfPitch', 'Occupation', 'Gender', 'NumberOfPersonVisiting', 'NumberOfFollowups', 'ProductPitched', 'PreferredPropertyStar', 'MaritalStatus', 'NumberOfTrips', 'Passport', 'PitchSatisfactionScore', 'OwnCar', 'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome']

with st.form("prediction_form"):
    st.subheader("Customer Demographics")
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        gender = st.selectbox("Gender", ["Male", "Female", "Fe Male"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
    with col2:
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        city_tier = st.selectbox("City Tier", [1, 2, 3], index=0)
    with col3:
        monthly_income = st.number_input("Monthly Income", min_value=0, value=20000)
        own_car = st.selectbox("Owns Car?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        passport = st.selectbox("Has Passport?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")

    st.subheader("Interaction Details")
    col4, col5, col6 = st.columns(3)
    with col4:
        type_of_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
        product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
        duration_of_pitch = st.number_input("Duration of Pitch (mins)", min_value=0, value=15)
    with col5:
        num_followups = st.number_input("Number of Follow-ups", min_value=0, value=3)
        pitch_satisfaction = st.slider("Pitch Satisfaction Score", 1, 5, 3)
        num_trips = st.number_input("Number of Trips", min_value=0, value=2)
    with col6:
        num_person_visiting = st.number_input("Number of Persons Visiting", min_value=1, value=2)
        num_children_visiting = st.number_input("Number of Children Visiting", min_value=0, value=1)
        preferred_property_star = st.selectbox("Preferred Property Star", [3.0, 4.0, 5.0], index=0)

    submit_button = st.form_submit_button("Predict Purchase Decision")

if submit_button:
    # Assemble inputs into a pandas DataFrame matching original training features (excluding Target)
    input_data = pd.DataFrame({
        'Age': [age],
        'TypeofContact': [type_of_contact],
        'CityTier': [city_tier],
        'DurationOfPitch': [duration_of_pitch],
        'Occupation': [occupation],
        'Gender': [gender],
        'NumberOfPersonVisiting': [num_person_visiting],
        'NumberOfFollowups': [num_followups],
        'ProductPitched': [product_pitched],
        'PreferredPropertyStar': [preferred_property_star],
        'MaritalStatus': [marital_status],
        'NumberOfTrips': [num_trips],
        'Passport': [passport],
        'PitchSatisfactionScore': [pitch_satisfaction],
        'OwnCar': [own_car],
        'NumberOfChildrenVisiting': [num_children_visiting],
        'Designation': [designation],
        'MonthlyIncome': [monthly_income]
    })

    # Make prediction
    prediction = model.predict(input_data)[0]
    prediction_proba = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")
    if prediction == 1:
        st.success(f"🎯 **Recommended Purchase Decision: YES** (Probability: {prediction_proba:.2%})")
    else:
        st.warning(f"🛑 **Recommended Purchase Decision: NO** (Probability of purchase: {prediction_proba:.2%})")