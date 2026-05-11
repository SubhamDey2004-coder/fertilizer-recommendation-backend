import torch
import joblib
import numpy as np

from app.model import FertilizerNet
from app.preprocessing import preprocess_input

from app.config import (
    MODEL_PATH,
    TARGET_ENCODER_PATH
)

# ===================== LOAD CHECKPOINT =====================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=torch.device("cpu")
)

input_dim = checkpoint["input_dim"]

num_classes = checkpoint["num_classes"]

# ===================== LOAD MODEL =====================

model = FertilizerNet(
    input_dim,
    num_classes
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

# ===================== TARGET ENCODER =====================

target_encoder = joblib.load(
    TARGET_ENCODER_PATH
)

# ===================== PREDICTION FUNCTION =====================

def predict_fertilizer(data_dict):

    processed_data = preprocess_input(
        data_dict
    )

    tensor_data = torch.tensor(
        processed_data,
        dtype=torch.float32
    )

    with torch.no_grad():

        outputs = model(tensor_data)

        probabilities = torch.softmax(
            outputs,
            dim=1
        ).numpy()[0]

    # ===================== TOP 3 =====================

    top_indices = np.argsort(
        probabilities
    )[::-1][:3]

    fertilizer_details = {

        "urea":
        "High nitrogen fertilizer useful for vegetative crop growth.",

        "dap":
        "Contains nitrogen and phosphorus. Good for root and early plant development.",

        "mop":
        "Rich in potassium and improves disease resistance.",

        "ssp":
        "Provides phosphorus for strong root development.",

        "npk":
        "Balanced fertilizer containing nitrogen, phosphorus, and potassium.",

        "compost":
        "Organic fertilizer that improves soil health and fertility.",

        "zinc sulphate":
        "Micronutrient fertilizer used to correct zinc deficiency."
    }

    predictions = []

    for idx in top_indices:

        fertilizer = target_encoder.inverse_transform(
            [idx]
        )[0]

        confidence = float(
            probabilities[idx] * 100
        )

        predictions.append({

            "fertilizer":
            fertilizer,

            "confidence":
            round(confidence, 2),

            "reason":
            fertilizer_details.get(
                fertilizer.lower(),
                "Recommended based on soil and crop conditions."
            )
        })

    return {

        "top_predictions":
        predictions
    }