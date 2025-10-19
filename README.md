# 🧠 DeepCSAT - E-commerce Customer Satisfaction Prediction

This project predicts **customer satisfaction levels** for an e-commerce business using machine learning. It includes data preprocessing, exploratory data analysis (EDA), and model deployment via **Streamlit**.

---

## 📁 Folder Structure

DeepCSAT_Ecommerce/
│
├── notebooks/
│ ├── data/
│ │ └── eCommerce_Customer_support_data.csv
│ └── images/
│ └── (all charts and plots saved as PNG files)
│
├── models/
│ ├── best_model.pkl
│ └── scaler.pkl
│
├── ML_Submission_Template.ipynb
│
├── app.py
│
├── requirements.txt
│
└── README.md


---

## ⚙️ Setup Instructions

1. **Install Dependencies**

   Run the following command in your terminal:
   ```bash
   pip install -r requirements.txt


2.  Run the Machine Learning Notebook

     Open and execute the notebook:

     ML_Submission_Template.ipynb

     This notebook performs all EDA and modeling steps.

All generated charts are automatically saved as .png files inside the images/ folder.

3.  Run the Streamlit App

     Once the model and scaler are ready, run the Streamlit app:

     streamlit run app.py

📊 Output

EDA Results: Charts and visualizations are saved in /notebooks/images/

Trained Models: Saved in /models/

Deployed Application: Accessible locally via Streamlit

🧩 Tech Stack

Language: Python

Frameworks: Streamlit, scikit-learn

Libraries: pandas, numpy, matplotlib, seaborn

Model Serialization: joblib

✨ Author

Manthan Balla
B.E. Artificial Intelligence & Data Science