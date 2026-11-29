"""
Export the trained Keras model to ONNX so the web app can run without TensorFlow.

    python src/export_onnx.py

Needs the training requirements (pip install -r requirements-train.txt).
Writes models/brain_tumor.onnx (about 9 MB).
"""

import os
import subprocess
import sys
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from tensorflow import keras

KERAS_PATH = os.path.join("models", "brain_tumor_cnn.keras")
ONNX_PATH = os.path.join("models", "brain_tumor.onnx")


def main():
    model = keras.models.load_model(KERAS_PATH)
    with tempfile.TemporaryDirectory() as tmp:
        saved = os.path.join(tmp, "saved_model")
        model.export(saved)  # TensorFlow SavedModel
        subprocess.run(
            [sys.executable, "-m", "tf2onnx.convert", "--saved-model", saved,
             "--output", ONNX_PATH, "--opset", "15"],
            check=True,
        )
    print(f"Saved {ONNX_PATH}")


if __name__ == "__main__":
    main()
