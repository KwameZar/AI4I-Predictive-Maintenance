import sys
from pathlib import Path

import streamlit as st

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Src.predict import predict_machine_failure

st.set_page_config(
    page_title="AI4I Predictive Maintenance",
    page_icon="⚙️",
    layout="centered"
)


st.title("⚙️ AI4I Predictive Maintenance")

st.write(
    "Enter the machine measurements below to predict the probability "
    "of machine failure."
)


st.subheader("Machine Measurements")


col1, col2 = st.columns(2)

with col1:
    air_temperature = st.number_input(
        "Air temperature [K]",
        min_value=250.0,
        max_value=350.0,
        value=300.0
    )

    rotational_speed = st.number_input(
        "Rotational speed [rpm]",
        min_value=0,
        max_value=5000,
        value=1500
    )

    tool_wear = st.number_input(
        "Tool wear [min]",
        min_value=0,
        max_value=300,
        value=120
    )

with col2:
    process_temperature = st.number_input(
        "Process temperature [K]",
        min_value=250.0,
        max_value=400.0,
        value=310.0
    )

    torque = st.number_input(
        "Torque [Nm]",
        min_value=0.0,
        max_value=100.0,
        value=45.0
    )

    machine_type = st.selectbox(
        "Machine Type",
        ["H", "L", "M"]
    )


# Calculate features required by the trained model
diff_temperature = process_temperature - air_temperature
power = torque * rotational_speed

st.subheader("Calculated Features")

st.write(f"Diff temperature: {diff_temperature:.2f} K")
st.write(f"Power: {power:.2f}")

machine_data = {
    "Air temperature [K]": air_temperature,
    "Process temperature [K]": process_temperature,
    "Rotational speed [rpm]": rotational_speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear,
    "Diff temperature": diff_temperature,
    "Power": power,
    "Type": machine_type
}

if st.button("Predict Machine Failure"):

    prediction, probability = predict_machine_failure(machine_data)

    st.write(f"Probability of failure: {probability:.2%}")

    st.progress(probability)

    if probability < 0.20:
        st.success("🟢 Low Risk")

    elif probability < 0.50:
        st.warning("🟡 Moderate Risk")

    elif probability < 0.80:
        st.warning("🟠 High Risk")

    else:
        st.error("🔴 Critical Risk")

    if probability < 0.20:
        st.info(
            "The machine is currently operating at a low predicted "
            "risk of failure."
        )

    elif probability < 0.50:
        st.info(
            "The model detects a moderate predicted risk of machine "
            "failure. Consider monitoring the machine closely."
        )

    elif probability < 0.80:
        st.info(
            "The machine has a high predicted risk of failure. "
            "Inspection or preventive maintenance may be appropriate."
        )

    else:
        st.info(
            "The machine has a critical predicted risk of failure. "
            "Immediate inspection or preventive maintenance should "
            "be considered."
        )

st.divider()

st.subheader("About This Model")

st.write(
    "This application uses a Gradient Boosting Classifier trained "
    "on the AI4I 2020 Predictive Maintenance dataset to estimate "
    "the probability of machine failure."
)

st.write("The model uses the following machine measurements:")

st.markdown("""
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine type
- Difference between process and air temperature
- Power
""")

st.write(
    "Power is calculated as rotational speed × torque, while "
    "difference in temperature is calculated as process temperature "
    "− air temperature."
)

st.warning(
    "This prediction is a machine-learning estimate based on the "
    "patterns learned from the training data. It should not be "
    "treated as a guarantee that a machine will or will not fail."
)