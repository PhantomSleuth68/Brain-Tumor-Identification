"""
Backend Inference Services for Brain Tumor MRI Classification.
Runs the exported ONNX model with onnxruntime (no TensorFlow needed at serving time).
Educational demonstration only - not for clinical or medical diagnostics.
"""

import io
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "brain_tumor.onnx"
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
IMG_SIZE = 128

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

_session = None


def load_model():
    """Loads the ONNX model once (called at startup)."""
    global _session
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"ONNX model not found at '{MODEL_PATH}'. Create it with `python src/export_onnx.py`."
        )
    _session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    print(f"ONNX model loaded from {MODEL_PATH}")
    return _session


def get_model():
    """Returns the loaded session (loads it on first use)."""
    return _session if _session is not None else load_model()


def _resize_axis(arr: np.ndarray, out_size: int, axis: int) -> np.ndarray:
    """Bilinear resize along one axis (half-pixel centers, no antialiasing)."""
    in_size = arr.shape[axis]
    coords = np.maximum((np.arange(out_size, dtype=np.float32) + 0.5) * (in_size / out_size) - 0.5, 0.0)
    lo = np.minimum(np.floor(coords).astype(np.int64), in_size - 1)
    hi = np.minimum(lo + 1, in_size - 1)
    frac = (coords - lo).astype(np.float32)
    shape = [1] * arr.ndim
    shape[axis] = out_size
    frac = frac.reshape(shape)
    return np.take(arr, lo, axis=axis) * (1.0 - frac) + np.take(arr, hi, axis=axis) * frac


def resize_like_tensorflow(image: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Matches tf.image.resize(method='bilinear'), which the model was trained and evaluated with.
    Pillow's resize() uses a different algorithm and measurably lowers accuracy (~77% -> ~70%)."""
    out = _resize_axis(image.astype(np.float32), size, axis=0)
    return _resize_axis(out, size, axis=1)


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Decodes image bytes, forces RGB, resizes to 128x128 and adds a batch dimension.
    The model's internal Rescaling layer applies the MobileNetV2 scaling."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    resized = resize_like_tensorflow(np.asarray(image, dtype=np.float32))
    return np.expand_dims(resized, axis=0).astype(np.float32)


def predict_brain_tumor(image_bytes: bytes) -> dict:
    """Runs inference on uploaded image bytes and returns structured educational prediction results."""
    session = get_model()
    batch = preprocess_image(image_bytes)
    preds = session.run(None, {session.get_inputs()[0].name: batch})[0][0]

    pred_idx = int(np.argmax(preds))
    predicted_class = CLASS_NAMES[pred_idx]
    meta = METADATA[predicted_class]

    return {
        "predicted_class": predicted_class,
        "confidence": float(preds[pred_idx]),
        "probabilities": [
            {"label": name, "confidence": float(prob)} for name, prob in zip(CLASS_NAMES, preds)
        ],
        "description": meta["description"],
        "recommendation": meta["recommendation"],
    }
