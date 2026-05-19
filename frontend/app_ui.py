import streamlit as st
import requests
from PIL import Image
import os

st.set_page_config(page_title="Universal MedAI Dashboard", layout="wide")

st.title("🏥 Universal Medical Diagnostic AI")
st.sidebar.header("Configuration")

# Category Selection
category = st.sidebar.selectbox(
    "Select Diagnostic Specialty:",
    ("Pulmonary (Lungs)", "Orthopedic (Bones/Joints)", "Neurological (Brain/Neurons)")
)

st.write(f"Current Mode: **{category} Analysis**")
uploaded_file = st.file_uploader(f"Upload {category} scan (X-Ray/MRI/CT)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    
    image = Image.open(uploaded_file)
    with col1:
        st.subheader("Source Radiograph")
        st.image(image, use_column_width=True)
    
    if st.button("Execute Deep Diagnostic Pipeline"):
        with st.spinner(f'Analyzing {category} layers...'):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            data_payload = {"category": category}
            
            try:
                response = requests.post("http://localhost:8000/predict", files=files, data=data_payload)
                data = response.json()
                
                with col2:
                    st.subheader("AI Diagnostic Output")
                    st.success(f"Verdict: {data['verdict']}")
                    st.info(f"Confidence: {data['confidence_score']}")
                    
                    if os.path.exists(data["processed_image_url"]):
                        st.image(data["processed_image_url"], caption='Grad-CAM Localization Heatmap', use_column_width=True)
            
            except Exception as e:
                st.error(f"Backend Connection Error: {e}")

st.sidebar.markdown("---")
st.sidebar.info("Note: Using ResNet50 Base Weights for Real-time Simulation.")