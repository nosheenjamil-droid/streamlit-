
import streamlit as st
import pickle
import numpy as np


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Linear Regression Prediction",
    page_icon="📈",
    layout="centered"
)

# -----------------------------
# Load Model and Label Encoder
# -----------------------------
@st.cache_resource
def load_files():
    with open("linear_regression_model.pkl", "rb") as model_file:
        model = pickle.load(model_file)

    with open("label_encoders.pkl", "rb") as encoder_file:
        encoder = pickle.load(encoder_file)

    return model, encoder


try:
    model, label_encoder = load_files()
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

# -----------------------------
# UI
# -----------------------------
st.title("📈 Linear Regression Prediction")
st.write("Enter the required information below to get a prediction.")

st.divider()

# -----------------------------
# Input
# -----------------------------
st.subheader("Enter Input")

user_input = st.text_input(
    "Enter categorical value",
    placeholder="Example: Male"
)

numeric_input = st.number_input(
    "Enter numerical value",
    value=0.0
)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔮 Predict", use_container_width=True):

    if user_input == "":
        st.warning("Please enter a categorical value.")
    else:
        try:
            # Encode categorical input
            encoded_value = label_encoder.transform([user_input])[0]

            # Create input for model
            input_data = np.array([
                [encoded_value, numeric_input]
            ])

            # Prediction
            prediction = model.predict(input_data)

            st.success("Prediction completed!")

            st.metric(
                label="Predicted Value",
                value=f"{prediction[0]:.2f}"
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

st.divider()

st.caption("Powered by Streamlit + Linear Regression")