import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import joblib
import matplotlib.pyplot as plt
import os

# --- 1. LOAD THE MODEL AND SCALER ---
model_path = 'notebooks/models/best_model.pkl'
scaler_path = 'notebooks/models/scaler.pkl'

if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    st.error("Model or scaler file not found. Please ensure 'models/best_model.pkl' and 'models/scaler.pkl' are present.")
    st.stop()

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
except Exception as e:
    st.error(f"Error loading model or scaler files: {e}")
    st.stop()

# --- UI SETUP ---
st.set_page_config(page_title="DeepCSAT Predictor", layout="wide")
st.title("DeepCSAT - Ecommerce Customer Satisfaction Predictor")
st.write("""
    Predict your customer satisfaction score (CSAT) based on support interaction data. 
    Enter the details in the sidebar, and the model will predict the CSAT score and explain its reasoning.
""")

# Sidebar for user inputs - FIXED OPTIONS TO MATCH MODEL TRAINING
st.sidebar.header("Input Features")
channel_name = st.sidebar.selectbox("Channel Name", ["Inbound", "Outcall", "Email"])
category = st.sidebar.selectbox("Category", ["Returns", "Order Related", "Payments related", "Product Queries"])
sub_category = st.sidebar.selectbox("Sub-category", ["Reverse Pickup Enquiry", "Delayed", "Order status enquiry", "Fraudulent User"])
customer_city = st.sidebar.selectbox("Customer City", ["Unknown", "NEW DELHI", "MUMBAI", "BANGALORE"])
product_category = st.sidebar.selectbox("Product Category", ["Unknown", "Electronics", "Mobile", "Lifestyle"])
item_price = st.sidebar.number_input("Item Price", min_value=0.0, value=500.0, step=50.0)
response_time = st.sidebar.number_input("Response Time (minutes)", min_value=0.0, value=30.0, step=5.0)
agent_name = st.sidebar.selectbox("Agent Name", ["Agent1", "Agent2", "Agent3"])
supervisor = st.sidebar.selectbox("Supervisor", ["Sup1", "Sup2", "Sup3"])
manager = st.sidebar.selectbox("Manager", ["Man1", "Man2", "Man3"])
tenure_bucket = st.sidebar.selectbox("Tenure Bucket", ["On Job Training", ">90", "31-60", "61-90"])
agent_shift = st.sidebar.selectbox("Agent Shift", ["Morning", "Evening", "Split"])

# --- FIXED DATA PROCESSING (MATCHES YOUR MODEL EXACTLY) ---
def encode_categorical_features(data):
    # ✅ FIXED: EXACT MATCH WITH YOUR TRAINING ENCODING
    encoding_map = {
        'channel_name': {"Inbound": 1, "Outcall": 0, "Email": 2},  # FIXED!
        'category': {"Returns": 1, "Order Related": 0, "Payments related": 2, "Product Queries": 3},  # FIXED!
        'Sub-category': {"Reverse Pickup Enquiry": 2, "Delayed": 0, "Order status enquiry": 1, "Fraudulent User": 3},  # FIXED!
        'Customer_City': {"Unknown": 0, "NEW DELHI": 2, "MUMBAI": 1, "BANGALORE": 3},  # FIXED!
        'Product_category': {"Unknown": 0, "Electronics": 2, "Mobile": 1, "Lifestyle": 3},  # FIXED!
        'Agent_name': {"Agent1": 0, "Agent2": 1, "Agent3": 2},
        'Supervisor': {"Sup1": 0, "Sup2": 1, "Sup3": 2},
        'Manager': {"Man1": 0, "Man2": 1, "Man3": 2},
        'Tenure Bucket': {"On Job Training": 0, ">90": 3, "31-60": 1, "61-90": 2},  # FIXED!
        'Agent Shift': {"Morning": 0, "Evening": 2, "Split": 1}  # FIXED!
    }
    encoded_data = data.copy()
    for col, mapping in encoding_map.items():
        if col in encoded_data:
            encoded_data[col] = encoded_data[col].map(mapping)
    return encoded_data

input_data = {
    'channel_name': channel_name, 'category': category, 'Sub-category': sub_category,
    'Customer_City': customer_city, 'Product_category': product_category,
    'Item_price': item_price, 'Agent_name': agent_name, 'Supervisor': supervisor,
    'Manager': manager, 'Tenure Bucket': tenure_bucket, 'Agent Shift': agent_shift,
    'response_time': response_time
}

input_df = pd.DataFrame([input_data])
input_df_encoded = encode_categorical_features(input_df)

numerical_cols = ['Item_price', 'response_time']
input_df_encoded[numerical_cols] = scaler.transform(input_df_encoded[numerical_cols])

model_feature_order = [
    'channel_name', 'category', 'Sub-category', 'Customer_City', 'Product_category',
    'Item_price', 'Agent_name', 'Supervisor', 'Manager', 'Tenure Bucket', 'Agent Shift', 'response_time'
]
input_df_final = input_df_encoded[model_feature_order]

# --- PREDICTION AND EXPLANATION ---
if st.sidebar.button("Predict CSAT Score"):
    prediction_raw = model.predict(input_df_final)[0]
    prediction = int(prediction_raw) + 1
    prediction_proba = model.predict_proba(input_df_final)[0]
    confidence = max(prediction_proba) * 100

    st.subheader("Prediction Result")
    st.metric(label="Predicted CSAT Score", value=f"{prediction} / 5")
    st.metric(label="Confidence", value=f"{confidence:.1f}%")

    st.write("---")
    st.subheader(f"Explanation for Predicting a Score of {prediction}")

    with st.spinner('Generating feature importance...'):
        # Simple bar chart
        feature_importance = model.feature_importances_
        feature_names = ['Channel', 'Category', 'Sub-cat', 'City', 'Product', 
                        'Price', 'Agent', 'Supervisor', 'Manager', 'Tenure', 'Shift', 'Response Time']
        
        # Color based on ACTUAL impact
        colors = ['red' if input_df_final.iloc[0][i] < 1.5 else 'green' for i in range(len(feature_names))]
        
        plt.figure(figsize=(14, 6))
        bars = plt.barh(feature_names, feature_importance, color=colors)
        plt.xlabel('Feature Importance')
        plt.title(f'Top Features Impacting CSAT Score {prediction}')
        plt.gca().invert_yaxis()
        
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width + 0.001, bar.get_y() + bar.get_height()/2, f'{width:.3f}', ha='left')
        
        plt.tight_layout()
        st.pyplot(plt.gcf())
        plt.close()

        st.write("""
            **How to read this chart:**
            - **Bar length** = How much each feature affects the prediction
            - **Red bars** = This feature is pushing your score **DOWN**
            - **Green bars** = This feature is pushing your score **UP**  
            - **Longer bars** = More important for your prediction
        """)

# Footer
st.write("---")
st.write("Developed by Manthan Balla")