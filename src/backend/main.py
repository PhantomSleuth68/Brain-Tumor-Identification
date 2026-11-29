"""
FastAPI Application for Brain Tumor Classification.
Exposes REST API endpoints for educational demonstration and analysis.
NOTICE: FOR EDUCATIONAL DEMO PURPOSES ONLY. NOT FOR MEDICAL USE OR CLINICAL DIAGNOSIS.
"""

import os
import io
from contextlib import asynccontextmanager
from PIL import Image

from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.backend.schemas import PredictionResponse
from src.backend.services import predict_brain_tumor, load_model, MODEL_PATH

# Maximum allowed upload size: 4 MB (Vercel rejects request bodies above ~4.5 MB)
MAX_FILE_SIZE_BYTES = 4 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg", "image/webp"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler: Loads model once into memory at application startup."""
    print("Application starting up...")
    try:
        load_model()
        print("Model preloaded successfully into memory.")
    except Exception as e:
        print(f"Startup notice: Model not preloaded ({e}). Will load upon first prediction if available.")
    yield
    print("Application shutting down...")


app = FastAPI(
    title="Brain Tumor Classification API (Educational Demo)",
    description=(
        "REST API for classifying brain MRI scans into four classes using deep learning transfer learning. "
        "EDUCATIONAL DEMONSTRATION ONLY. STRICTLY NOT FOR MEDICAL USE OR CLINICAL DIAGNOSIS."
    ),
    version="2.0.0",
    lifespan=lifespan
)

# Robust CORS Configuration:
# Specific trusted origins or configurable via env var.
# Credentials are set to False when allowing wildcard, or specific origins when credentials are True.
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    """Returns the health status of the backend, model status, and educational notice."""
    model_exists = MODEL_PATH.exists()
    return {
        "status": "healthy",
        "model_trained": model_exists,
        "purpose": "educational_demo",
        "medical_disclaimer": "NOT FOR MEDICAL USE OR CLINICAL DIAGNOSIS",
        "message": "Brain Tumor MRI classification educational service is operational."
    }


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_image(file: UploadFile = File(...)):
    """
    Accepts an uploaded brain MRI image, validates format/size, executes inference,
    and returns class probabilities with educational information.
    """
    # 1. Validate MIME content type
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid file format '{file.content_type}'. "
                "Please upload a valid image file (JPEG, PNG, or WebP)."
            )
        )

    # 2. Check model existence
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction model is not trained yet. Please run `python src/train.py` first."
        )

    # 3. Read image bytes and validate file size
    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty."
        )

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File size exceeds the 4 MB limit (received {len(image_bytes) / (1024 * 1024):.2f} MB). "
                "Please upload an image under 4 MB."
            )
        )

    # 4. Validate image file integrity with PIL
    try:
        test_img = Image.open(io.BytesIO(image_bytes))
        test_img.verify()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Corrupted or invalid image file. The uploaded data could not be parsed as an image."
        )

    # 5. Execute inference
    try:
        prediction_result = predict_brain_tumor(image_bytes)
        return prediction_result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error executing model inference: {str(e)}"
        )


# Local development: serve the web page from ./public.
# On Vercel the platform serves public/ from its CDN, so we must not mount it ourselves.
if not os.getenv("VERCEL"):
    app.mount("/", StaticFiles(directory="public", html=True), name="static")
