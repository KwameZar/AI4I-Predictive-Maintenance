
from fastapi.testclient import TestClient

from Src.api import app


# Create a test client for our API
client = TestClient(app)


def test_health_endpoint():
    """
    Test that the health endpoint responds successfully.
    """

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_endpoint():
    """
    Test that the prediction endpoint returns a valid prediction.
    """

    machine_data = {
        "Type": "M",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 45.0,
        "Tool wear [min]": 120
    }

    response = client.post("/predict", json=machine_data)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert 0 <= result["failure_probability"] <= 1
    assert result["threshold"] == 0.27
    assert result["result"] in [
        "Machine failure predicted",
        "No machine failure predicted"
    ]


def test_prediction_rejects_missing_fields():
    """
    Test that the API rejects incomplete machine data.
    """

    machine_data = {
        "Type": "M",
        "Air temperature [K]": 300.0
    }

    response = client.post("/predict", json=machine_data)

    assert response.status_code == 422
