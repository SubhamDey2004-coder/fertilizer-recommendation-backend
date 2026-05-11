import joblib
import pandas as pd

from app.config import (
    FEATURE_COLUMNS,
    CATEGORICAL_COLUMNS,
    SCALER_PATH,
    LABEL_ENCODER_PATH
)

# ===================== LOAD =====================

scaler = joblib.load(SCALER_PATH)

label_encoders = joblib.load(
    LABEL_ENCODER_PATH
)


# ===================== PREPROCESS =====================

def preprocess_input(data_dict):

    df = pd.DataFrame([data_dict])

    # ===================== ENCODE =====================

    for col in CATEGORICAL_COLUMNS:

        encoder = label_encoders[col]

        known_classes = [

            str(x).lower()

            for x in encoder.classes_
        ]

        value = str(
            df[col][0]
        ).lower()

        if value not in known_classes:

            value = known_classes[0]

        mapping = {

            cls.lower(): idx

            for idx, cls in enumerate(
                encoder.classes_
            )
        }

        df[col] = mapping[value]

    # ===================== ORDER =====================

    df = df[FEATURE_COLUMNS]

    # ===================== SCALE =====================

    scaled = scaler.transform(df)

    return scaled