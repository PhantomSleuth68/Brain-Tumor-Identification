"""
Train/test overlap check.

In this dataset, many images in Testing/ are near-identical copies of images in Training/.
So a single "test accuracy" number mixes two very different things:
  - "twins":     test images that have a near-copy in the training set (easy, model has seen them)
  - "non-twins": genuinely unseen images (the honest generalization number)

Usage (from project root, after training):
    python src/check_overlap.py
Writes data/overlap_report.json and prints the numbers.
"""

import os
os.environ["KERAS_HOME"] = os.path.abspath("models/keras_cache")
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

ROOT = os.path.join("data", "raw", "Brain-Tumor-Classification-DataSet-master")
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
MODEL_PATH = os.path.join("models", "brain_tumor_cnn.keras")
THRESHOLD = 3.0  # mean absolute pixel difference (0-255) on a 32x32 grayscale thumbnail


def list_split(split):
    paths, labels = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        folder = os.path.join(ROOT, split, cls)
        for name in sorted(os.listdir(folder)):
            paths.append(os.path.join(folder, name))
            labels.append(idx)
    return paths, np.array(labels)


def thumb(path):
    img = Image.open(path).convert("L").resize((32, 32), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32).ravel()


def load_for_model(path):
    raw = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(raw, (128, 128)).numpy()  # same resize as image_dataset_from_directory


def main():
    train_paths, _ = list_split("Training")
    test_paths, y_test = list_split("Testing")

    train_thumbs = np.stack([thumb(p) for p in train_paths])
    is_twin = np.array([np.abs(train_thumbs - thumb(p)).mean(axis=1).min() < THRESHOLD for p in test_paths])

    model = keras.models.load_model(MODEL_PATH)
    x_test = np.stack([load_for_model(p) for p in test_paths])
    y_pred = model.predict(x_test, batch_size=64, verbose=0).argmax(axis=1)

    def acc(mask):
        return float((y_pred[mask] == y_test[mask]).mean()) if mask.sum() else float("nan")

    report = {
        "test_images": int(len(y_test)),
        "test_images_with_near_copy_in_training": int(is_twin.sum()),
        "accuracy_all": acc(np.ones_like(is_twin)),
        "accuracy_with_near_copy": acc(is_twin),
        "accuracy_without_near_copy": acc(~is_twin),
    }
    os.makedirs("data", exist_ok=True)
    with open(os.path.join("data", "overlap_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
