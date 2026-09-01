from Src.predict import predict_machine_failure


def test_predict_machine_failure():

    machine_data = {
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 45.0,
        "Tool wear [min]": 120,
        "Diff temperature": 10.0,
        "Power": 7.0,
        "Type": "M"
    }

    prediction, probability = predict_machine_failure(machine_data)

    # Prediction must be either 0 or 1
    assert prediction in [0, 1]

    # Probability must be between 0 and 1
    assert 0 <= probability <= 1