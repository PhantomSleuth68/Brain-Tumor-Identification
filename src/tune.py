"""
Hyperparameter Tuning Script for Brain Tumor MRI Classification
Evaluates configurations strictly on the validation set.
"""

import os
import time
import json
os.environ['KERAS_HOME'] = os.path.abspath('models/keras_cache')
os.environ['MPLCONFIGDIR'] = os.path.abspath('data')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

TRAIN_DIR = os.path.join("data", "raw", "Brain-Tumor-Classification-DataSet-master", "Training")

# Augmentation only for training
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.10),
], name="augmentation")

def get_datasets(batch_size=32):
    train_raw = keras.utils.image_dataset_from_directory(
        TRAIN_DIR, validation_split=0.20, subset="training",
        seed=42, image_size=(128, 128), batch_size=batch_size, label_mode="categorical"
    )
    val_raw = keras.utils.image_dataset_from_directory(
        TRAIN_DIR, validation_split=0.20, subset="validation",
        seed=42, image_size=(128, 128), batch_size=batch_size, label_mode="categorical"
    )
    AUTOTUNE = tf.data.AUTOTUNE
    def augment_fn(images, labels):
        return data_augmentation(images, training=True), labels
    
    train_ds = train_raw.map(augment_fn, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val_ds = val_raw.prefetch(AUTOTUNE)
    return train_ds, val_ds

def create_model(dropout=0.3):
    inputs = keras.Input(shape=(128, 128, 3), name="input_image")
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess")(inputs)
    base = keras.applications.MobileNetV2(
        input_shape=(128, 128, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="fc1")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(4, activation="softmax", name="output")(x)
    return keras.Model(inputs, outputs)

def run_tuning():
    configs = [
        {"name": "Config-1", "lr": 1e-3, "dropout": 0.2, "batch_size": 32, "epochs": 5},
        {"name": "Config-2", "lr": 1e-3, "dropout": 0.3, "batch_size": 32, "epochs": 5},
        {"name": "Config-3", "lr": 5e-4, "dropout": 0.3, "batch_size": 32, "epochs": 5},
        {"name": "Config-4", "lr": 1e-3, "dropout": 0.3, "batch_size": 16, "epochs": 5},
    ]

    results = []
    print("=" * 60)
    print("HYPERPARAMETER TUNING SEARCH (VALIDATION DATA ONLY)")
    print("=" * 60)

    for cfg in configs:
        print(f"\nEvaluating {cfg['name']}: lr={cfg['lr']}, dropout={cfg['dropout']}, batch_size={cfg['batch_size']}")
        train_ds, val_ds = get_datasets(batch_size=cfg["batch_size"])
        model = create_model(dropout=cfg["dropout"])
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=cfg["lr"]),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        t0 = time.time()
        hist = model.fit(train_ds, validation_data=val_ds, epochs=cfg["epochs"], verbose=1)
        dur = time.time() - t0

        best_val_loss = float(min(hist.history["val_loss"]))
        best_val_acc = float(max(hist.history["val_accuracy"]))
        final_val_loss = float(hist.history["val_loss"][-1])
        final_val_acc = float(hist.history["val_accuracy"][-1])

        print(f"--> {cfg['name']} in {dur:.1f}s | Val Loss: {final_val_loss:.4f} (best: {best_val_loss:.4f}) | Val Acc: {final_val_acc*100:.2f}% (best: {best_val_acc*100:.2f}%)")
        
        results.append({
            "Config": cfg["name"],
            "LR": cfg["lr"],
            "Dropout": cfg["dropout"],
            "Batch Size": cfg["batch_size"],
            "Epochs": cfg["epochs"],
            "Duration (s)": round(dur, 1),
            "Final Val Loss": round(final_val_loss, 4),
            "Best Val Loss": round(best_val_loss, 4),
            "Final Val Acc (%)": round(final_val_acc * 100, 2),
            "Best Val Acc (%)": round(best_val_acc * 100, 2)
        })

    print("\n" + "=" * 70)
    print("HYPERPARAMETER TUNING RESULTS TABLE")
    print("=" * 70)
    print(f"{'Config':<10} | {'LR':<7} | {'Dropout':<7} | {'Batch':<6} | {'Time (s)':<9} | {'Val Loss':<9} | {'Best Val Acc':<12}")
    print("-" * 70)
    for r in results:
        print(f"{r['Config']:<10} | {r['LR']:<7} | {r['Dropout']:<7} | {r['Batch Size']:<6} | {r['Duration (s)']:<9} | {r['Best Val Loss']:<9.4f} | {r['Best Val Acc (%)']:<11.2f}%")

    # Pick best config by lowest Best Val Loss
    best_cfg = min(results, key=lambda x: x["Best Val Loss"])
    print("\n" + "=" * 70)
    print(f"Selected Best Configuration: {best_cfg['Config']} (Best Val Loss: {best_cfg['Best Val Loss']:.4f}, Best Val Acc: {best_cfg['Best Val Acc (%)']}%)")
    print("=" * 70)

    # Save to JSON in data directory
    os.makedirs("data", exist_ok=True)
    out_file = os.path.join("data", "hyperparameter_tuning_results.json")
    with open(out_file, "w") as f:
        json.dump({"results": results, "best": best_cfg}, f, indent=2)
    print(f"Saved tuning results to {out_file}")

if __name__ == "__main__":
    run_tuning()
