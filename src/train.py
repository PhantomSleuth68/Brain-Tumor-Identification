"""
Brain Tumor MRI Classification - CNN Training Script
Dataset: SartajBhuvaji Brain Tumor Classification (4 classes)
Architecture: Custom 4-block CNN with GlobalAveragePooling
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks

# Reproducibility
tf.random.set_seed(42)
np.random.seed(42)

IMG_SIZE = (128, 128)
NUM_CLASSES = 4
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]


def build_model(input_shape=(128, 128, 3), num_classes=4, dropout_rate=0.25):
    """
    Custom CNN using the Functional API.
    
    Architecture:
      - Rescaling layer (normalises [0,255] -> [0,1]) — always applied
      - 4 Convolutional blocks: Conv2D → BatchNorm → ReLU → MaxPool → Dropout
        Filters: 32 → 64 → 128 → 256
      - GlobalAveragePooling2D (compact, avoids overfitting vs Flatten)
      - Dense(256) + BatchNorm + ReLU + Dropout(0.5)
      - Dense(num_classes) with Softmax output
    """
    inputs = keras.Input(shape=input_shape, name="input_image")

    # Normalise pixel values to [0, 1] — always active (train and val)
    x = layers.Rescaling(1.0 / 255.0, name="rescaling")(inputs)

    # ── Conv Block 1 ─────────────────────────────────────────────────────────
    x = layers.Conv2D(32, (3, 3), padding="same", name="conv1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(dropout_rate, name="drop1")(x)

    # ── Conv Block 2 ─────────────────────────────────────────────────────────
    x = layers.Conv2D(64, (3, 3), padding="same", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(name="relu2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(dropout_rate + 0.05, name="drop2")(x)

    # ── Conv Block 3 ─────────────────────────────────────────────────────────
    x = layers.Conv2D(128, (3, 3), padding="same", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.ReLU(name="relu3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(dropout_rate + 0.10, name="drop3")(x)

    # ── Conv Block 4 ─────────────────────────────────────────────────────────
    x = layers.Conv2D(256, (3, 3), padding="same", name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.ReLU(name="relu4")(x)
    x = layers.MaxPooling2D((2, 2), name="pool4")(x)
    x = layers.Dropout(dropout_rate + 0.15, name="drop4")(x)

    # ── Classifier Head ───────────────────────────────────────────────────────
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, name="fc1")(x)
    x = layers.BatchNormalization(name="bn5")(x)
    x = layers.ReLU(name="relu5")(x)
    x = layers.Dropout(0.5, name="drop5")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="BrainTumorCNN")


def build_augmentation_model():
    """
    Augmentation-only sub-model, applied as a layer during training.
    Because this is a Keras model (not a Sequential wrapper), calling it with
    training=True correctly enables stochastic operations on the training batches.
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.10),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )


def plot_history(history, output_dir):
    """Saves training/validation accuracy and loss curves."""
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs_range = range(len(loss))

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Train Accuracy", color="#4f46e5", linewidth=2)
    plt.plot(epochs_range, val_acc, label="Val Accuracy", color="#06b6d4", linewidth=2)
    plt.legend(loc="lower right")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Train Loss", color="#4f46e5", linewidth=2)
    plt.plot(epochs_range, val_loss, label="Val Loss", color="#ef4444", linewidth=2)
    plt.legend(loc="upper right")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path)
    plt.close()
    print(f"Training curves saved → {path}")


def plot_confusion_matrix(y_true, y_pred, class_names, output_dir):
    """Saves a styled confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Confusion Matrix",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path)
    plt.close()
    print(f"Confusion matrix saved → {path}")


def train_model(epochs=25, batch_size=32, lr=3e-4, dropout=0.25):
    """Full training pipeline."""
    dataset_root = os.path.join("data", "raw", "Brain-Tumor-Classification-DataSet-master")
    train_dir = os.path.join(dataset_root, "Training")
    test_dir  = os.path.join(dataset_root, "Testing")

    if not os.path.exists(train_dir):
        raise FileNotFoundError(
            f"Training dir not found: {train_dir}\nRun  python src/eda.py  first."
        )

    print("\n── Loading datasets ─────────────────────────────────────────────────")

    # image_dataset_from_directory returns uint8 tensors by default.
    # We keep them as-is here and let the Rescaling layer inside the model
    # convert them to float32 in [0,1].  This avoids double-scaling issues.
    common_kwargs = dict(image_size=IMG_SIZE, batch_size=batch_size, label_mode="categorical", seed=42)

    train_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir, validation_split=0.20, subset="training", **common_kwargs
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir, validation_split=0.20, subset="validation", **common_kwargs
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        test_dir, shuffle=False, **common_kwargs
    )

    class_names = train_raw.class_names
    print(f"Classes : {class_names}")
    print(f"Train batches : {len(train_raw)}  |  Val batches : {len(val_raw)}  |  Test batches : {len(test_raw)}")

    # ── Build augmentation model ──────────────────────────────────────────────
    augment = build_augmentation_model()

    # Apply augmentation only to TRAINING data (cast to float32 first so the
    # random ops work correctly, then model's Rescaling converts back cleanly —
    # actually Rescaling handles uint8 fine, but augmentation layers need float)
    def augment_fn(images, labels):
        images = tf.cast(images, tf.float32)
        images = augment(images, training=True)
        return images, labels

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_raw.map(augment_fn, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val_ds   = val_raw.prefetch(AUTOTUNE)
    test_ds  = test_raw.prefetch(AUTOTUNE)

    # ── Build model ───────────────────────────────────────────────────────────
    # NOTE: Because training data goes through augment_fn (float32),
    # the Rescaling(1/255) inside the model will scale values that are already
    # in [0,255] float range — which is correct.
    # Val / test data come in as uint8; Rescaling handles uint8 → float correctly.
    model = build_model(input_shape=(*IMG_SIZE, 3), num_classes=len(class_names), dropout_rate=dropout)
    model.summary()

    # ── Compile ───────────────────────────────────────────────────────────────
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # ── Callbacks ─────────────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    ckpt_path = os.path.join("models", "brain_tumor_cnn.keras")

    my_callbacks = [
        callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        callbacks.ModelCheckpoint(filepath=ckpt_path, monitor="val_accuracy", save_best_only=True, verbose=1),
    ]

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\n── Training ─────────────────────────────────────────────────────────")
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=my_callbacks)

    print("\n── Training complete ─────────────────────────────────────────────────")
    plot_history(history, "data")

    # Reload best checkpoint for evaluation
    if os.path.exists(ckpt_path):
        print(f"Loading best model from {ckpt_path} …")
        model = keras.models.load_model(ckpt_path)

    # ── Evaluate on held-out test set ─────────────────────────────────────────
    print("\n── Test-set Evaluation ──────────────────────────────────────────────")
    y_true, y_pred_probs = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_pred_probs.extend(preds)
        y_true.extend(np.argmax(labels.numpy(), axis=1))

    y_true = np.array(y_true)
    y_pred = np.argmax(np.array(y_pred_probs), axis=1)

    report = classification_report(y_true, y_pred, target_names=class_names)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    accuracy  = np.mean(y_true == y_pred)

    print(report)
    print(f"✅ Test Accuracy  : {accuracy * 100:.2f}%")
    print(f"✅ Macro F1-Score : {macro_f1 * 100:.2f}%")

    plot_confusion_matrix(y_true, y_pred, class_names, "data")

    os.makedirs("data", exist_ok=True)
    metrics_path = os.path.join("data", "evaluation_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(f"Accuracy      : {accuracy * 100:.2f}%\n")
        f.write(f"Macro F1-Score: {macro_f1 * 100:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(report)
    print(f"Metrics saved → {metrics_path}")

    return accuracy, macro_f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Brain Tumor CNN")
    parser.add_argument("--epochs",     type=int,   default=25,   help="Max training epochs")
    parser.add_argument("--batch_size", type=int,   default=32,   help="Batch size")
    parser.add_argument("--lr",         type=float, default=3e-4, help="Initial learning rate")
    parser.add_argument("--dropout",    type=float, default=0.25, help="Base dropout rate")
    args = parser.parse_args()

    train_model(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, dropout=args.dropout)
