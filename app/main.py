from fastapi import FastAPI
from app.schemas import FertilizerInput
from fastapi.middleware.cors import CORSMiddleware
from app.predictor import predict_fertilizer

# ===================== APP =====================

app = FastAPI(
    title="Fertilizer Recommendation API"
)

app.add_middleware(

    CORSMiddleware,

    allow_origins=["*"],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],
)

# ===================== HOME =====================

@app.get("/")

def home():

    return {

        "message":
        "Fertilizer Recommendation API Running"
    }

# ===================== PREDICT =====================

@app.post("/predict")

def predict(data: FertilizerInput):

    prediction = predict_fertilizer(
        data.dict()
    )

    return {

        "success": True,

        "prediction": prediction
    }