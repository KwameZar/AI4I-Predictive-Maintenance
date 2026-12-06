
from fastapi import FastAPI
from pydantic import BaseModel, Field

from Src.predict import predict_machine_failure, load_threshold
from Src.monitoring import initialize_monitoring_db, log_prediction


# Create the FastAPI application
app = FastAPI(
    title="AI4I Predictive Maintenance API",
    description="API for predicting machine failures using machine learning.",
    version="1.0.0",
)


# Initialize the prediction monitoring database
initialize_monitoring_db()


# Define the expected input data
class MachineData(BaseModel):
    Type: str = Field(description="Machine quality type: L, M, or H")
    air_temperature: float = Field(alias="Air temperature [K]")
    process_temperature: float = Field(alias="Process temperature [K]")
    rotational_speed: float = Field(alias="Rotational speed [rpm]")
    torque: float = Field(alias="Torque [Nm]")
    tool_wear: float = Field(alias="Tool wear [min]")


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "Predictive Maintenance API is running."
    }


# Prediction endpoint
@app.post("/predict")
def predict(machine: MachineData):

    # Convert API input into the format expected by the prediction function
    machine_data = {
        "Type": machine.Type,
        "Air temperature [K]": machine.air_temperature,
        "Process temperature [K]": machine.process_temperature,
        "Rotational speed [rpm]": machine.rotational_speed,
        "Torque [Nm]": machine.torque,
        "Tool wear [min]": machine.tool_wear,
    }

    # Generate prediction
    prediction, probability = predict_machine_failure(machine_data)

    # Load the selected classification threshold
    threshold = load_threshold()

    # Record the prediction in the monitoring database
    log_prediction(
        machine_data=machine_data,
        prediction=prediction,
        probability=probability,
        threshold=threshold,
    )

    return {
        "prediction": prediction,
        "failure_probability": probability,
        "threshold": threshold,
        "result": (
            "Machine failure predicted"
            if prediction == 1
            else "No machine failure predicted"
        )
    }
