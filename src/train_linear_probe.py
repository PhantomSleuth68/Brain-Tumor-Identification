"""
Linear-probe baseline: frozen MobileNetV2 features + logistic regression.

Why this exists: on this dataset, the fine-tuned MobileNetV2 (55% test) and the Keras-trained
head (~61% test) both lost to this much simpler approach (~75% test). Simple + stable beat clever.

What it does:
  1. Extracts 1280-d features with a frozen, ImageNet-pretrained MobileNetV2 (no training).
  2. Picks the regularization strength C using a validation split of Training/ only.
  3. Refits on all of Training/, evaluates ONCE on Testing/.
  4. Exports a Keras model (preprocess -> MobileNetV2 -> GAP -> Dense softmax) to
     models/brain_tumor_cnn.keras so the FastAPI backend works unchanged.

Run from the project root:  python src/train_linear_probe.py
"""

import os
os.environ["KERAS_HOME"] = os.path.abspath("models/keras_cache")
os.environ["MPLCONFIGDIR"] = os.path.abspath("data")

import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

ROOT = os.path.join("data", "raw", "Brain-Tumor-Classification-DataSet-master")
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
IMG_SIZE = (128, 128)
MODEL_PATH = os.path.join("models", "brain_tumor_cnn.keras")


def list_split(split):
    paths, labels = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        folder = os.path.join(ROOT, split, cls)
        for name in sorted(os.listdir(folder)):
            paths.append(os.path.join(folder, name))
            labels.append(idx)
    return paths, np.array(labels)


def load_image(path):
    raw = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(raw, IMG_SIZE).numpy()  # same resize as image_dataset_from_directory


def main():
    train_paths, y_train = list_split("Training")
    test_paths, y_test = list_split("Testing")
    x_train = np.stack([load_image(p) for p in train_paths])
    x_test = np.stack([load_image(p) for p in test_paths])

    # Frozen feature extractor (preprocessing + base + global average pooling)
    inputs = keras.Input(shape=(*IMG_SIZE, 3), name="input_image")
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(inputs)
    base = keras.applications.MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    x = base(x, training=False)
    features = layers.GlobalAveragePooling2D(name="gap")(x)
    extractor = keras.Model(inputs, features, name="feature_extractor")

    f_train = extractor.predict(x_train, batch_size=64, verbose=0)
    f_test = extractor.predict(x_test, batch_size=64, verbose=0)

    # Choose C on a validation split of Training only (Testing is not touched here)
    idx = np.arange(len(y_train))
    tr, va = train_test_split(idx, test_size=0.2, random_state=42, stratify=y_train)
    best_c, best_acc = None, -1.0
    for c in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=c, max_iter=3000).fit(f_train[tr], y_train[tr])
        acc = accuracy_score(y_train[va], clf.predict(f_train[va]))
        print(f"C={c:<5} validation accuracy = {acc * 100:.2f}%")
        if acc > best_acc:
            best_c, best_acc = c, acc
    print(f"Selected C = {best_c}")

    # Refit on all of Training, evaluate once on Testing
    clf = LogisticRegression(C=best_c, max_iter=3000).fit(f_train, y_train)
    y_pred = clf.predict(f_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4)
    print(f"\nTest accuracy: {acc * 100:.2f}% | macro F1: {macro_f1 * 100:.2f}%\n{report}")

    # Export as a Keras model so the backend works unchanged
    head = layers.Dense(len(CLASS_NAMES), activation="softmax", name="output")
    outputs = head(features)
    model = keras.Model(inputs, outputs, name="BrainTumorLinearProbe")
    head.set_weights([clf.coef_.T.astype(np.float32), clf.intercept_.astype(np.float32)])
    keras_pred = model.predict(x_test, batch_size=64, verbose=0).argmax(axis=1)
    assert (keras_pred == y_pred).mean() > 0.99, "Exported Keras model does not match sklearn predictions"
    model.save(MODEL_PATH)
    print(f"Saved Keras model -> {MODEL_PATH}")

    os.makedirs("data", exist_ok=True)
    with open(os.path.join("data", "evaluation_metrics.txt"), "w") as f:
        f.write("Architecture  : Frozen MobileNetV2 features + logistic regression (linear probe)\n")
        f.write(f"Selected C    : {best_c} (validation accuracy {best_acc * 100:.2f}%)\n")
        f.write(f"Test Accuracy : {acc * 100:.2f}%\n")
        f.write(f"Macro F1      : {macro_f1 * 100:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(report)


if __name__ == "__main__":
    main()
