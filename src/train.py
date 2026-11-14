"""
Brain Tumor MRI Classification - Model Training and Evaluation Pipeline
Includes:
- Baseline custom CNN (for comparative evaluation)
- Transfer Learning with MobileNetV2 (ImageNet weights)
- Two-phase training: Head training (frozen base) + Fine-tuning top layers
- Early stopping and ModelCheckpoint on validation loss
- Single held-out test set evaluation at the end
"""

import os
# Must set KERAS_HOME before importing tensorflow/keras so Keras finds local cached weights
os.environ["KERAS_HOME"] = os.path.abspath("models/keras_cache")
os.environ["MPLCONFIGDIR"] = os.path.abspath("data")

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

# Reproducibility seeds
tf.random.set_seed(42)
np.random.seed(42)

IMG_SIZE = (128, 128)
NUM_CLASSES = 4
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]


def build_augmentation_model():
    """Augmentation applied only to training dataset."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),
        ],
        name="augmentation",
    )


def build_custom_cnn(input_shape=(128, 128, 3), num_classes=4, dropout_rate=0.25):
    """
    Original baseline custom CNN architecture.
    Kept for benchmarking and comparison.
    """
    inputs = keras.Input(shape=input_shape, name="input_image")
    x = layers.Rescaling(1.0 / 255.0, name="rescaling")(inputs)

    # Conv Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", name="conv1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(dropout_rate, name="drop1")(x)

    # Conv Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(name="relu2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(dropout_rate + 0.05, name="drop2")(x)

    # Conv Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.ReLU(name="relu3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(dropout_rate + 0.10, name="drop3")(x)

    # Conv Block 4
    x = layers.Conv2D(256, (3, 3), padding="same", name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.ReLU(name="relu4")(x)
    x = layers.MaxPooling2D((2, 2), name="pool4")(x)
    x = layers.Dropout(dropout_rate + 0.15, name="drop4")(x)

    # Classifier Head (with original flawed Dropout -> BatchNorm pattern)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, name="fc1")(x)
    x = layers.BatchNormalization(name="bn5")(x)
    x = layers.ReLU(name="relu5")(x)
    x = layers.Dropout(0.5, name="drop5")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="BaselineCustomCNN")


def build_transfer_model(input_shape=(128, 128, 3), num_classes=4, dropout_rate=0.30):
    """
    MobileNetV2 Transfer Learning Architecture.
    - Preprocessing layer built directly into model: scales [0, 255] -> [-1, 1]
    - Pretrained MobileNetV2 base initialized with ImageNet weights
    - GlobalAveragePooling2D + Dense head (Dense -> BatchNorm -> ReLU -> Dropout) + Softmax
    """
    inputs = keras.Input(shape=input_shape, name="input_image")

    # Built-in exact MobileNetV2 preprocessing: (x / 127.5) - 1.0
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(inputs)

    # Pretrained base
    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    # Feed into base
    x = base_model(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, name="fc1")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.ReLU(name="relu_head")(x)
    x = layers.Dropout(dropout_rate, name="drop1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="BrainTumorMobileNetV2")
    return model, base_model


def plot_combined_history(hist1, hist2, output_dir):
    """Plots combined training and validation curves across training and fine-tuning phases."""
    acc = hist1.history.get("accuracy", []) + (hist2.history.get("accuracy", []) if hist2 else [])
    val_acc = hist1.history.get("val_accuracy", []) + (hist2.history.get("val_accuracy", []) if hist2 else [])
    loss = hist1.history.get("loss", []) + (hist2.history.get("loss", []) if hist2 else [])
    val_loss = hist1.history.get("val_loss", []) + (hist2.history.get("val_loss", []) if hist2 else [])
    epochs_range = range(1, len(loss) + 1)
    phase1_len = len(hist1.history.get("loss", []))

    plt.figure(figsize=(14, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, [a * 100 for a in acc], label="Train Accuracy", color="#4f46e5", linewidth=2)
    plt.plot(epochs_range, [va * 100 for va in val_acc], label="Val Accuracy", color="#06b6d4", linewidth=2)
    if hist2:
        plt.axvline(x=phase1_len, color="#f59e0b", linestyle="--", label="Fine-Tuning Start")
    plt.legend(loc="lower right")
    plt.title("Model Accuracy Curve", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, linestyle="--", alpha=0.5)

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Train Loss", color="#4f46e5", linewidth=2)
    plt.plot(epochs_range, val_loss, label="Val Loss", color="#ef4444", linewidth=2)
    if hist2:
        plt.axvline(x=phase1_len, color="#f59e0b", linestyle="--", label="Fine-Tuning Start")
    plt.legend(loc="upper right")
    plt.title("Model Loss Curve", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Training curves saved -> {path}")


def plot_confusion_matrix(y_true, y_pred, class_names, output_dir):
    """Plots and saves the confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Confusion Matrix (Held-out Test Set)",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold"
            )
    fig.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved -> {path}")


def train_model(
    epochs=7,
    fine_tune_epochs=0,
    batch_size=32,
    lr=1e-3,
    fine_tune_lr=1e-5,
    dropout=0.30,
    model_type="transfer"
):
    """
    Complete model training pipeline.
    - Loads training and validation datasets.
    - Applies augmentation on training data only.
    - Early-stops and checkpoints on val_loss.
    - Evaluates on held-out test set once at the end.
    """
    dataset_root = os.path.join("data", "raw", "Brain-Tumor-Classification-DataSet-master")
    train_dir = os.path.join(dataset_root, "Training")
    test_dir = os.path.join(dataset_root, "Testing")

    if not os.path.exists(train_dir):
        raise FileNotFoundError(
            f"Training directory not found at: {train_dir}\nPlease run `python src/eda.py` first."
        )

    print("\n" + "=" * 65)
    print("LOADING DATASETS (80% Train, 20% Validation, Held-out Test)")
    print("=" * 65)

    common_kwargs = dict(
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        seed=42
    )

    train_raw = keras.utils.image_dataset_from_directory(
        train_dir, validation_split=0.20, subset="training", **common_kwargs
    )
    val_raw = keras.utils.image_dataset_from_directory(
        train_dir, validation_split=0.20, subset="validation", **common_kwargs
    )
    test_raw = keras.utils.image_dataset_from_directory(
        test_dir, shuffle=False, **common_kwargs
    )

    class_names = train_raw.class_names
    print(f"Classes: {class_names}")
    print(f"Train batches : {len(train_raw)} | Val batches : {len(val_raw)} | Test batches : {len(test_raw)}")

    # Augmentation on training data only
    augment = build_augmentation_model()
    AUTOTUNE = tf.data.AUTOTUNE

    def augment_fn(images, labels):
        return augment(images, training=True), labels

    train_ds = train_raw.map(augment_fn, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val_ds = val_raw.prefetch(AUTOTUNE)
    test_ds = test_raw.prefetch(AUTOTUNE)

    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    ckpt_path = os.path.join("models", "brain_tumor_cnn.keras")

    if model_type == "baseline":
        print("\n" + "=" * 65)
        print("BUILDING BASELINE CUSTOM CNN")
        print("=" * 65)
        model = build_custom_cnn(input_shape=(*IMG_SIZE, 3), num_classes=len(class_names), dropout_rate=dropout)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        my_callbacks = [
            callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
            callbacks.ModelCheckpoint(filepath=ckpt_path, monitor="val_loss", save_best_only=True, verbose=1),
        ]
        history1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=my_callbacks)
        history2 = None

    else:
        print("\n" + "=" * 65)
        print("BUILDING MOBILENETV2 TRANSFER LEARNING MODEL")
        print("=" * 65)
        model, base_model = build_transfer_model(
            input_shape=(*IMG_SIZE, 3),
            num_classes=len(class_names),
            dropout_rate=dropout
        )
        model.summary()

        # Phase 1: Feature Extraction (Frozen Base)
        print("\n" + "-" * 65)
        print("PHASE 1: TRAINING CLASSIFIER HEAD (BASE FROZEN)")
        print("-" * 65)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        phase1_callbacks = [
            callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
            callbacks.ModelCheckpoint(filepath=ckpt_path, monitor="val_loss", save_best_only=True, verbose=1),
        ]

        history1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=phase1_callbacks
        )

        phase1_best = float(min(history1.history["val_loss"]))
        history2 = None
        if fine_tune_epochs > 0:
            # Phase 2: Fine-Tuning Top 50 Layers
            print("\n" + "-" * 65)
            print("PHASE 2: FINE-TUNING TOP 50 LAYERS AT LOW LEARNING RATE")
            print("-" * 65)
            base_model.trainable = True
            for layer in base_model.layers[:-50]:
                layer.trainable = False
            for layer in base_model.layers[-50:]:
                # Keep batch normalization frozen in base
                if isinstance(layer, layers.BatchNormalization):
                    layer.trainable = False
                else:
                    layer.trainable = True

            trainable_count = sum(np.prod(p.shape) for p in model.trainable_weights)
            print(f"Trainable parameters during fine-tuning: {trainable_count:,}")

            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=fine_tune_lr),
                loss="categorical_crossentropy",
                metrics=["accuracy"]
            )

            phase2_callbacks = [
                callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
                callbacks.ModelCheckpoint(filepath=ckpt_path, monitor="val_loss", save_best_only=True, verbose=1,
                                      initial_value_threshold=phase1_best),
            ]

            history2 = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=fine_tune_epochs,
                callbacks=phase2_callbacks
            )

    # Save training curves
    plot_combined_history(history1, history2, "data")

    # Reload best checkpoint on val_loss
    if os.path.exists(ckpt_path):
        print(f"\nLoading best checkpoint saved on val_loss from: {ckpt_path}")
        model = keras.models.load_model(ckpt_path)

    # =========================================================================
    # STEP 4: HELD-OUT TEST SET EVALUATION (ONCE, AT THE END)
    # =========================================================================
    print("\n" + "=" * 65)
    print("STEP 4: FINAL EVALUATION ON HELD-OUT TEST SET (394 images)")
    print("=" * 65)

    y_true, y_pred_probs = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_pred_probs.extend(preds)
        y_true.extend(np.argmax(labels.numpy(), axis=1))

    y_true = np.array(y_true)
    y_pred = np.argmax(np.array(y_pred_probs), axis=1)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)

    print(f"\nOverall Test Accuracy : {acc * 100:.2f}%")
    print(f"Macro F1-Score        : {macro_f1 * 100:.2f}%")
    print(f"Weighted F1-Score     : {weighted_f1 * 100:.2f}%\n")
    print("Detailed Classification Report:")
    print(report)

    # Plot styled confusion matrix
    plot_confusion_matrix(y_true, y_pred, class_names, "data")

    # Save evaluation metrics
    metrics_path = os.path.join("data", "evaluation_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("Architecture  : MobileNetV2 Transfer Learning\n")
        f.write(f"Test Accuracy : {acc * 100:.2f}%\n")
        f.write(f"Macro F1      : {macro_f1 * 100:.2f}%\n")
        f.write(f"Weighted F1   : {weighted_f1 * 100:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(report)
    print(f"Evaluation metrics written -> {metrics_path}")

    # Save baseline vs improved comparison table
    comparison_path = os.path.join("data", "model_comparison.json")
    comparison_data = {
        "baseline_custom_cnn": {
            "test_accuracy": "24.11%",
            "macro_f1": "16.62%",
            "glioma_recall": "36.00%",
            "meningioma_recall": "0.00%",
            "no_tumor_recall": "0.00%",
            "pituitary_recall": "80.00%",
            "note": "Numbers hard-coded from an earlier run, NOT recomputed. The cause of the failure was never tested (hypothesis: Dropout/BatchNorm interaction)."
        },
        "improved_mobilenetv2": {
            "test_accuracy": f"{acc * 100:.2f}%",
            "macro_f1": f"{macro_f1 * 100:.2f}%",
            "weighted_f1": f"{weighted_f1 * 100:.2f}%"
        }
    }
    with open(comparison_path, "w") as f:
        json.dump(comparison_data, f, indent=2)
    print(f"Model comparison saved -> {comparison_path}")

    return acc, macro_f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Brain Tumor Classification CNN")
    parser.add_argument("--epochs", type=int, default=7, help="Phase 1 head training epochs")
    parser.add_argument("--fine_tune_epochs", type=int, default=0, help="Phase 2 fine-tuning epochs (0 = skip; fine-tuning at 1e-4 was unstable)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--fine_tune_lr", type=float, default=1e-5, help="Fine-tuning learning rate")
    parser.add_argument("--dropout", type=float, default=0.30, help="Head dropout rate")
    parser.add_argument("--model_type", type=str, default="transfer", choices=["transfer", "baseline"])
    args = parser.parse_args()

    train_model(
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        fine_tune_lr=args.fine_tune_lr,
        dropout=args.dropout,
        model_type=args.model_type
    )
