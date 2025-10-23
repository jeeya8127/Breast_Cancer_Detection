import streamlit as st
import pandas as pd
import pickle

with open("breast_cancer_detector.pickle", "rb") as file:
    model = pickle.load(file)

st.title("🩺 Breast Cancer Detection App")
st.write("""
Upload a CSV file with tumor features to predict whether each sample is Malignant or Benign.
The CSV should have all 30 features your model was trained on.
""")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        input_data = pd.read_csv(uploaded_file)
        
        predictions = model.predict(input_data)
        
        input_data['Prediction'] = ["Benign" if p==1 else "Malignant" for p in predictions]
        
        st.success("Predictions complete!")
        st.dataframe(input_data)
        
        csv = input_data.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Predictions as CSV",
            data=csv,
            file_name="predictions.csv",
            mime="text/csv"
        )
        
    except Exception as e:
        st.error(f"Error processing file: {e}")

