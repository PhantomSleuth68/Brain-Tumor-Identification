import os
import io
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_PATH = "models/brain_tumor_cnn.keras"
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]

# Medical explanations and clinician recommendations
METADATA = {
    "glioma_tumor": {
        "description": "Gliomas are primary brain tumors that originate in glial cells, which surround and support neurons in the brain. They can be slow-growing or highly aggressive.",
        "recommendation": "Urgent referral to a neuro-oncologist and neurosurgeon is recommended. Obtain contrast-enhanced MRI brain scans, perform visual field tests, and evaluate for surgical resection/biopsy options."
    },
    "meningioma_tumor": {
        "description": "Meningiomas are typically benign, slow-growing tumors arising from the meninges—the membranes that envelop the brain and spinal cord.",
        "recommendation": "Neurosurgical consultation is advised. For asymptomatic, stable meningiomas, conservative monitoring with periodic MRI scans may be appropriate. Symptomatic or growing tumors may require surgical removal or radiation."
    },
    "no_tumor": {
        "description": "The MRI scan shows no detectable signs of a brain tumor in the cerebrum, cerebellum, or brainstem.",
        "recommendation": "Normal diagnostic findings. Correlate clinically with client symptoms. Continue diagnostic exploration for non-neoplastic causes of symptoms as indicated."
    },
    "pituitary_tumor": {
        "description": "Pituitary tumors are growths in the pituitary gland at the base of the brain. They are usually benign (adenomas) but can affect hormone production and press on the optic chiasm.",
        "recommendation": "Referral to an endocrinologist and a neurosurgeon is indicated. Recommended diagnostic workups include endocrine hormone serum screening (PRL, GH, ACTH, Cortisol, TSH/Free T4) and visual field perimetry exams."
    }
}

_model = None

def get_model():
    """Lazily loads the saved TensorFlow Keras model."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run training first.")
        _model = tf.keras.models.load_model(MODEL_PATH)
        print("TensorFlow model loaded successfully.")
    return _model

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Loads, converts to RGB, resizes, and prepares image for CNN prediction."""
    image = Image.open(io.BytesIO(image_bytes))
    
    # Ensure image is in RGB mode
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    # Resize to 128x128 matching our CNN input dimensions
    image = image.resize((128, 128))
    
    # Convert to float numpy array
    img_array = np.array(image, dtype=np.float32)
    
    # Add batch dimension: shape becomes (1, 128, 128, 3)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict_brain_tumor(image_bytes: bytes) -> dict:
    """Runs end-to-end inference on the image bytes and returns structured prediction results."""
    model = get_model()
    img_array = preprocess_image(image_bytes)
    
    # Predict probabilities (softmax output)
    preds = model.predict(img_array)[0]
    
    # Identify predicted class index
    pred_idx = np.argmax(preds)
    predicted_class = CLASS_NAMES[pred_idx]
    confidence = float(preds[pred_idx])
    
    # List of all label probabilities
    probabilities = [
        {"label": name, "confidence": float(prob)}
        for name, prob in zip(CLASS_NAMES, preds)
    ]
    
    meta = METADATA[predicted_class]
    
    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "description": meta["description"],
        "recommendation": meta["recommendation"]
    }
