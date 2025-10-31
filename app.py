import streamlit as st
import pickle
import pandas as pd

# Load trained model
model = pickle.load(open('car_price_model.pkl', 'rb'))
transformer = pickle.load(open('transform.pkl','rb'))

st.set_page_config(page_title="Car Price Prediction", layout="centered")

st.title("🚗 Car Price Prediction App")
st.markdown("Fill in the details below to get an estimated resale price of your car.")

# Static options (replace with actual unique values from your dataset if available)
car_names = [
    'Maruti Suzuki Swift VDI', 'Hyundai Grand i10', 'Honda City ZX',
    'Ford EcoSport Titanium', 'Tata Nexon', 'Toyota Innova Crysta'
]
companies = ['Maruti Suzuki', 'Hyundai', 'Tata', 'Mahindra', 'Ford', 'Toyota', 'Honda']
fuel_types = ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric']
owners = [1, 2, 3, 4, 5]

# Input widgets
name = st.selectbox("Car Name", car_names)
company = st.selectbox("Company", companies)
year = st.slider("Year of Purchase", 1990, 2025, 2015)
kms_driven = st.number_input("Kilometers Driven", min_value=0, step=500, value=30000)
fuel_type = st.selectbox("Fuel Type", fuel_types)
owner = st.selectbox("Owner Count", owners)

# Predict button
if st.button("Predict Price"):
    # Create input DataFrame
    input_df = pd.DataFrame([[name, company, year, kms_driven, fuel_type, owner]],
                            columns=['name', 'company', 'year', 'kms_driven', 'fuel_type', 'owner'])
    input_transformed = transformer.transform(input_df)
    prediction = model.predict(input_transformed)

    st.success(f"Estimated Car Price: ₹{int(prediction[0]):,}")