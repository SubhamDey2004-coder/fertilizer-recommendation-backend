FEATURE_COLUMNS = [

    'Soil_Type',
    'Soil_pH',
    'Soil_Moisture',
    'Nitrogen_Level',
    'Phosphorus_Level',
    'Potassium_Level',
    'Crop_Type',
    'Crop_Growth_Stage',
    'Season',
    'Irrigation_Type',
    'Previous_Crop',
    'Region',
    'Fertilizer_Used_Last_Season',
    'Yield_Last_Season'
]

CATEGORICAL_COLUMNS = [

    'Soil_Type',
    'Crop_Type',
    'Crop_Growth_Stage',
    'Season',
    'Irrigation_Type',
    'Previous_Crop',
    'Region'
]

MODEL_PATH = "models/fertilizer_model.pth"

SCALER_PATH = "models/scaler.pkl"

LABEL_ENCODER_PATH = "models/label_encoders.pkl"

TARGET_ENCODER_PATH = "models/target_encoder.pkl"