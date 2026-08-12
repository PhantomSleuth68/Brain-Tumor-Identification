import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from src.backend.schemas import PredictionResponse
from src.backend.services import predict_brain_tumor, MODEL_PATH

app = FastAPI(
    title="Brain Tumor Classification API",
    description="REST API for predicting brain tumor types from MRI scans using a custom CNN",
    version="1.1.0"
)

# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    """Returns the health status of the backend and the ML model."""
    model_exists = os.path.exists(MODEL_PATH)
    return {
        "status": "healthy",
        "model_trained": model_exists,
        "message": "Brain Tumor MRI classification service is operational."
    }

@app.post("/api/predict", response_model=PredictionResponse)
async def predict_image(file: UploadFile = File(...)):
    """Accepts an uploaded image file, processes it, and returns the classification confidence."""
    # Verify the uploaded file type is an image
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file format. Please upload an image file."
        )
    
    # Check if the trained model exists
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(
            status_code=503,
            detail="Prediction service is currently unavailable. The model has not been trained or exported."
        )
        
    try:
        # Read the file data
        image_bytes = await file.read()
        
        # Run CNN inference
        prediction_result = predict_brain_tumor(image_bytes)
        return prediction_result
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error executing model inference: {str(e)}"
        )

# Ensure the static files folder exists
os.makedirs("static", exist_ok=True)

# Mount the static files folder to serve the frontend interface
app.mount("/", StaticFiles(directory="static", html=True), name="static")
