from pydantic import BaseModel


class FertilizerInput(BaseModel):

    Soil_Type: str

    Soil_pH: float

    Soil_Moisture: float

    Nitrogen_Level: int

    Phosphorus_Level: int

    Potassium_Level: int

    Crop_Type: str

    Crop_Growth_Stage: str

    Season: str

    Irrigation_Type: str

    Previous_Crop: str

    Region: str

    Fertilizer_Used_Last_Season: float

    Yield_Last_Season: float