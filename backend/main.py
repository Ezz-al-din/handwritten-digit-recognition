from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image
import io
import os
from model import load_trained_model
from pydantic import BaseModel
from typing import List

# Global model variable
model = None
CLASS_NAMES = [str(i) for i in range(10)]

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model_path = "models/digit_cnn_model.h5"
    
    if os.path.exists(model_path):
        model = load_trained_model(model_path)
        print("✅ Model loaded successfully!")
    else:
        print(f"⚠️ Model not found at {model_path}. Please run train.py first!")
    yield

app = FastAPI(
    title="Digit Recognition API",
    description="CNN-based digit recognition (0-9) using MNIST dataset",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictionResponse(BaseModel):
    predicted_digit: str
    confidence: float
    all_probabilities: List[float]
    success: bool
    message: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    message: str

@app.get("/", tags=["Root"])
async def root():
    return {"message": "Welcome to Digit Recognition API", "docs": "/docs", "health": "/health"}

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "message": "API is running" if model else "Model not loaded. Run train.py first."
    }

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_digit(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        image = image.convert('L')
        image = image.resize((28, 28), Image.Resampling.LANCZOS)

        img_array = np.array(image).astype('float32') / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)

        predictions = model.predict(img_array, verbose=0)
        probabilities = predictions[0]
        predicted_class = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class])

        return {
            "predicted_digit": CLASS_NAMES[predicted_class],
            "confidence": round(confidence, 4),
            "all_probabilities": [round(float(p), 4) for p in probabilities],
            "success": True,
            "message": "Prediction successful"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

@app.post("/predict/base64", response_model=PredictionResponse, tags=["Prediction"])
async def predict_digit_base64(image_data: dict):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
    try:
        import base64
        image_string = image_data["image"].split(",")[1] if "," in image_data["image"] else image_data["image"]
        image = Image.open(io.BytesIO(base64.b64decode(image_string)))
        image = image.convert('L').resize((28, 28), Image.Resampling.LANCZOS)

        img_array = np.array(image).astype('float32') / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)

        predictions = model.predict(img_array, verbose=0)
        probabilities = predictions[0]
        predicted_class = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class])

        return {
            "predicted_digit": CLASS_NAMES[predicted_class],
            "confidence": round(confidence, 4),
            "all_probabilities": [round(float(p), 4) for p in probabilities],
            "success": True,
            "message": "Prediction successful"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

@app.get("/classes", tags=["Info"])
async def get_classes():
    return {"classes": CLASS_NAMES, "total_classes": len(CLASS_NAMES)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)