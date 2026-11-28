
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

# -------------------------------
# Page configuration
# -------------------------------
st.set_page_config(
    page_title="MaintenAI",
    page_icon="⚙️",
    layout="wide"
)

# -------------------------------
# Load trained model
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load("KNN-Maintaince-predictive machine.sav")

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Save your trained model first.")
    st.stop()

# -------------------------------
# Dashboard header
# -------------------------------
st.title("⚙️ Machine Predictive Maintenance")
st.caption("AI-powered machine failure prediction using KNN")

st.divider()

# -------------------------------
# Input section
# -------------------------------
st.subheader("Machine Operating Conditions")

col1, col2, col3 = st.columns(3)

with col1:
    product_type = st.selectbox(
        "Product Type",
        ["L", "M", "H"]
    )

    air_temp = st.number_input(
        "Air Temperature (K)",
        min_value=290.0,
        max_value=310.0,
        value=300.0
    )

with col2:
    process_temp = st.number_input(
        "Process Temperature (K)",
        min_value=300.0,
        max_value=320.0,
        value=310.0
    )

    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=1000,
        max_value=3000,
        value=1500
    )

with col3:
    torque = st.number_input(
        "Torque (Nm)",
        min_value=0.0,
        max_value=100.0,
        value=45.0
    )

    tool_wear = st.number_input(
        "Tool Wear (min)",
        min_value=0,
        max_value=300,
        value=200
    )

st.divider()

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔍 Predict Machine Condition",
             type="primary",
             use_container_width=True):

    type_mapping = {
    "H": 0,
    "L": 1,
    "M": 2
}

    input_data = pd.DataFrame([{
        "Type": type_mapping[product_type],
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    classes = list(model.classes_)

    failure_probability = probabilities[
        classes.index(1)
    ] * 100

    normal_probability = probabilities[
        classes.index(0)
    ] * 100

    # Store prediction history
    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.append({
        "Type": product_type,
        "Air Temperature": air_temp,
        "Process Temperature": process_temp,
        "Rotational Speed": rotational_speed,
        "Torque": torque,
        "Tool Wear": tool_wear,
        "Prediction": int(prediction),
        "Failure Estimate (%)": round(
            failure_probability, 2
        )
    })

    # -------------------------------
    # Prediction result
    # -------------------------------
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ MACHINE FAILURE PREDICTED")
    else:
        st.success("✅ NO MACHINE FAILURE PREDICTED")

    result1, result2 = st.columns(2)

    result1.metric(
        "No Failure Estimate",
        f"{normal_probability:.2f}%"
    )

    result2.metric(
        "Failure Estimate",
        f"{failure_probability:.2f}%"
    )

    # -------------------------------
    # Probability gauge
    # -------------------------------
    st.subheader("Failure Estimate Visualization")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=failure_probability,
        number={"suffix": "%"},
        title={"text": "Estimated Failure Class Probability"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#E4572E"},
            "steps": [
                {"range": [0, 30], "color": "#DDF3E4"},
                {"range": [30, 70], "color": "#FFF0CE"},
                {"range": [70, 100], "color": "#F9DADA"}
            ]
        }
    ))

    fig.update_layout(height=350)

    st.plotly_chart(fig, use_container_width=True)

    # -------------------------------
    # Probability comparison
    # -------------------------------
    probability_df = pd.DataFrame({
        "Condition": ["No Failure", "Failure"],
        "Estimate (%)": [
            normal_probability,
            failure_probability
        ]
    })

    chart = px.bar(
        probability_df,
        x="Condition",
        y="Estimate (%)",
        color="Condition",
        text="Estimate (%)",
        title="Prediction Probability Comparison"
    )

    chart.update_traces(texttemplate="%{text:.2f}%")
    chart.update_layout(showlegend=False)

    st.plotly_chart(chart, use_container_width=True)

    # -------------------------------
    # Input visualization
    # -------------------------------
    st.subheader("Entered Machine Parameters")

    parameter_df = pd.DataFrame({
        "Parameter": [
            "Air Temperature",
            "Process Temperature",
            "Rotational Speed",
            "Torque",
            "Tool Wear"
        ],
        "Value": [
            air_temp,
            process_temp,
            rotational_speed,
            torque,
            tool_wear
        ]
    })

    st.dataframe(
        parameter_df,
        use_container_width=True,
        hide_index=True
    )

# -------------------------------
# Prediction history
# -------------------------------
st.divider()
st.subheader("Prediction History")

if "history" in st.session_state and st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("Clear Prediction History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No predictions have been made yet.")
