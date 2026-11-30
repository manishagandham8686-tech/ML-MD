import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer


def load_model(model_path = "best_model.joblib"):
    """Load and return a trained model."""
    return joblib.load(model_path)


def make_prediction(model, input_data):
    """Generate a prediction and class probabilities for input data."""
    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)

    class_names = getattr(model, "classes_", [0, 1])
    # Pipeline objects expose classes_ as an attribute in modern scikit-learn.
    if hasattr(model, "named_steps"):
        class_names = model.named_steps["model"].classes_

    malignant_index = list(class_names).index(0)
    benign_index = list(class_names).index(1)

    return {
        "prediction": "Malignant" if prediction[0] == 0 else "Benign",
        "probabilities": {
            "malignant": float(probabilities[0][malignant_index]),
            "benign": float(probabilities[0][benign_index]),
        },
    }


if __name__ == "__main__":
    model = load_model()
    data = load_breast_cancer()

    feature_names = data.feature_names
    sample_input = dict(zip(feature_names, data.data[0]))

    # Modify a few values for demonstration.
    sample_input["mean radius"] = 15.0
    sample_input["mean texture"] = 18.0
    sample_input["mean perimeter"] = 100.0

    input_df = pd.DataFrame([sample_input], columns=feature_names)
    output = make_prediction(model, input_df)

    print("Model loaded successfully!")
    print("\nPrediction:", output["prediction"])
    print("\nPrediction Probabilities:")
    print("Malignant:", output["probabilities"]["malignant"])
    print("Benign:", output["probabilities"]["benign"])
