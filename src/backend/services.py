"""
Backend Inference Services for Brain Tumor MRI Classification.
Loads model once into memory and provides robust preprocessing and prediction.
Educational demonstration only - not for clinical or medical diagnostics.
"""

import os
import io
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_PATH = os.path.join("models", "brain_tumor_cnn.keras")
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]

# Educational information and academic references (NOT clinical medical advice)
METADATA = {
    "glioma_tumor": {
        "description": "Gliomas originate in glial supportive tissue surrounding neurons. In neuro-oncology education, they are studied by histological grade and infiltration patterns.",
        "recommendation": "Educational demonstration only. In real medical settings, formal radiological review by a licensed neuroradiologist and contrast-enhanced imaging are required."
    },
    "meningioma_tumor": {
        "description": "Meningiomas arise from the arachnoid cells of the meninges surrounding the brain and spinal cord. Typically slow-growing extra-axial lesions.",
        "recommendation": "Educational demonstration only. Actual diagnosis requires physician review, neurological examination, and serial volumetric MRI assessment."
    },
    "no_tumor": {
        "description": "The MRI scan displays no apparent tumorous masses or mass effect within intracranial cerebral structures.",
        "recommendation": "Educational demonstration only. Negative AI predictions cannot rule out pathology; clinical symptoms always warrant direct physician evaluation."
    },
    "pituitary_tumor": {
        "description": "Pituitary adenomas arise in the sella turcica at the skull base and are examined for potential endocrinological effects or optic chiasm involvement.",
        "recommendation": "Educational demonstration only. Real clinical evaluation requires pituitary protocol MRI scans and endocrinologist consultation."
    }
}

_model = None


def load_model():
    """Explicitly loads the trained TensorFlow Keras model once at application startup."""
    global _model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at '{MODEL_PATH}'. "
            "Please train the model first by running `python src/train.py`."
        )
    _model = tf.keras.models.load_model(MODEL_PATH)
    print(f"TensorFlow model loaded successfully from {MODEL_PATH}")
    return _model


def get_model():
    """Returns the preloaded model singleton (or loads it if not already loaded)."""
    global _model
    if _model is None:
        return load_model()
    return _model


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Decodes image bytes, ensures RGB mode, resizes to (128, 128), and converts to float32.
    The model's internal Rescaling layer applies the exact MobileNetV2 preprocessing.
    """
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize((128, 128))
    img_array = np.array(image, dtype=np.float32)
    # Add batch dimension: shape becomes (1, 128, 128, 3)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_brain_tumor(image_bytes: bytes) -> dict:
    """Runs inference on uploaded image bytes and returns structured educational prediction results."""
    model = get_model()
    img_array = preprocess_image(image_bytes)

    # Predict probabilities (softmax output)
    preds = model.predict(img_array, verbose=0)[0]

    pred_idx = int(np.argmax(preds))
    predicted_class = CLASS_NAMES[pred_idx]
    confidence = float(preds[pred_idx])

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
