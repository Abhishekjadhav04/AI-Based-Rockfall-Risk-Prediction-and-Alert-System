
import streamlit as st
import numpy as np
import joblib
import tensorflow as tf
from PIL import Image
import pandas as pd
import datetime
import plotly.express as px


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Rockfall Risk Predictor",
    page_icon="⛰️",
    layout="wide"
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_models():
    risk_model = joblib.load("models/tabular_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    cnn_model = tf.keras.models.load_model(
        "models/cnn_image_model.h5",
        compile=False
    )

    return risk_model, scaler, cnn_model


try:
    risk_model, scaler, cnn_model = load_models()
except Exception as e:
    st.error(f"Unable to load prediction models: {e}")
    st.stop()


# Application class order
classes = ["Low", "Moderate", "High", "Very High"]

# CNN output order based on alphabetical directory ordering
cnn_classes = ["High", "Low", "Moderate"]


# --------------------------------------------------
# APPLICATION TITLE
# --------------------------------------------------

st.title("⛰️ AI-Based Rockfall Risk Prediction System")

st.write(
    "Provide environmental sensor values and optionally "
    "upload a slope image to estimate rockfall risk."
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []


# --------------------------------------------------
# INPUT LAYOUT
# --------------------------------------------------

col1, col2, col3 = st.columns([1, 1, 1])


# --------------------------------------------------
# SENSOR INPUTS
# --------------------------------------------------

with col1:

    st.subheader("🌡️ Environmental Sensor Inputs")

    temperature = st.slider(
        "Temperature (°C)", 0.0, 50.0, 25.0
    )

    humidity = st.slider(
        "Humidity (%)", 0.0, 100.0, 60.0
    )

    rainfall = st.slider(
        "Rainfall (mm)", 0.0, 500.0, 50.0
    )

    soil_moisture = st.slider(
        "Soil Moisture (%)", 0.0, 100.0, 40.0
    )

    elevation = st.slider(
        "Elevation (m)", 0.0, 5000.0, 500.0
    )


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

with col2:

    st.subheader("🖼️ Upload Slope Image")

    uploaded_file = st.file_uploader(
        "Upload slope / rock image",
        type=["jpg", "jpeg", "png"]
    )

    uploaded_image = None

    if uploaded_file is not None:

        try:
            uploaded_image = Image.open(uploaded_file).convert("RGB")

            st.image(
                uploaded_image,
                caption="Uploaded Slope Image",
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Unable to read uploaded image: {e}")


# --------------------------------------------------
# RISK PREDICTION
# --------------------------------------------------

with col3:

    st.subheader("⚠️ Risk Prediction")

    if st.button("🔍 Predict Risk", use_container_width=True):

        if uploaded_file is not None and uploaded_image is None:
            st.error("Please upload a valid image.")
            st.stop()

        try:

            # --------------------------------------
            # TABULAR MODEL PREDICTION
            # --------------------------------------

            X_input = np.array([[
                temperature,
                humidity,
                rainfall,
                soil_moisture,
                elevation
            ]])

            X_scaled = scaler.transform(X_input)

            tab_raw_probs = risk_model.predict_proba(X_scaled)[0]

            # Align probabilities with application class order
            tab_probs = np.array([
                tab_raw_probs[
                    list(risk_model.classes_).index(c)
                ]
                for c in classes
            ])

            # --------------------------------------
            # IMAGE MODEL PREDICTION
            # --------------------------------------

            if uploaded_image is not None:

                img = uploaded_image.resize((224, 224))

                img_array = np.array(img, dtype=np.float32) / 255.0

                img_array = np.expand_dims(img_array, axis=0)

                cnn_raw_probs = cnn_model.predict(
                    img_array,
                    verbose=0
                )[0]

                # Map CNN outputs to application class order
                cnn_probability_map = {
                    class_name: float(probability)
                    for class_name, probability
                    in zip(cnn_classes, cnn_raw_probs)
                }

                cnn_probs = np.array([
                    cnn_probability_map.get(c, 0.0)
                    for c in classes
                ])

                # Weighted late fusion
                final_probs = (
                    0.4 * tab_probs +
                    0.6 * cnn_probs
                )

                prediction_method = "Sensor + Image Fusion"

            else:

                # Sensor-only prediction
                final_probs = tab_probs.copy()

                prediction_method = "Sensor-Based Prediction"

            # --------------------------------------
            # FINAL PREDICTION
            # --------------------------------------

            final_class = classes[np.argmax(final_probs)]

            st.success(f"Risk Level: {final_class}")

            st.caption(f"Prediction method: {prediction_method}")

            # --------------------------------------
            # PROBABILITY DISPLAY
            # --------------------------------------

            st.subheader("📊 Risk Probabilities")

            for i, class_name in enumerate(classes):

                probability = float(final_probs[i])

                st.write(
                    f"{class_name}: {probability * 100:.2f}%"
                )

                st.progress(
                    float(np.clip(probability, 0.0, 1.0))
                )

            # --------------------------------------
            # SAVE PREDICTION HISTORY
            # --------------------------------------

            current_time = datetime.datetime.now().strftime(
                "%H:%M:%S"
            )

            st.session_state.history.append({
                "Time": current_time,
                "Temperature": temperature,
                "Humidity": humidity,
                "Rainfall": rainfall,
                "Soil Moisture": soil_moisture,
                "Elevation": elevation,
                "Prediction Method": prediction_method,
                "Risk Level": final_class
            })

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

st.markdown("---")

st.subheader("📋 Prediction History")

history_df = pd.DataFrame(st.session_state.history)

if not history_df.empty:

    st.dataframe(
        history_df,
        use_container_width=True
    )

else:

    st.info("No predictions have been made yet.")


# --------------------------------------------------
# RISK TREND GRAPH
# --------------------------------------------------

st.subheader("📈 Rockfall Risk Trend")

if not history_df.empty:

    risk_map = {
        "Low": 0,
        "Moderate": 1,
        "High": 2,
        "Very High": 3
    }

    history_df["RiskScore"] = (
        history_df["Risk Level"].map(risk_map)
    )

    fig = px.line(
        history_df,
        x="Time",
        y="RiskScore",
        markers=True,
        title="Risk Level Trend Over Time"
    )

    fig.update_yaxes(
        tickvals=[0, 1, 2, 3],
        ticktext=["Low", "Moderate", "High", "Very High"]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "AI-powered environmental risk assessment system"
)
