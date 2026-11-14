import os
import zipfile
import urllib.request
import matplotlib.pyplot as plt

# Create directories
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("static", exist_ok=True)

DATASET_URL = "https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet/archive/refs/heads/master.zip"
ZIP_PATH = os.path.join("data", "dataset.zip")
EXTRACT_DIR = os.path.join("data", "raw")

def download_data():
    if not os.path.exists(ZIP_PATH):
        print(f"Downloading dataset from {DATASET_URL}...")
        try:
            import requests
            r = requests.get(DATASET_URL, stream=True)
            r.raise_for_status()
            with open(ZIP_PATH, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
            print("Download complete!")
        except Exception as e:
            print(f"Requests download failed: {e}. Trying urllib...")
            urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
            print("Download complete via urllib!")
    else:
        print("Dataset zip already exists.")

def extract_data():
    if not os.path.exists(EXTRACT_DIR):
        print("Extracting dataset...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)
        print("Extraction complete!")
    else:
        print("Dataset already extracted.")

def explore_data():
    # The zip contains a directory named "Brain-Tumor-Classification-DataSet-master"
    dataset_root = os.path.join(EXTRACT_DIR, "Brain-Tumor-Classification-DataSet-master")
    if not os.path.exists(dataset_root):
        print(f"Error: Could not find extracted folder at {dataset_root}")
        return
    
    # We expect Training and Testing folders
    for split in ["Training", "Testing"]:
        split_path = os.path.join(dataset_root, split)
        if not os.path.exists(split_path):
            print(f"Error: Split path {split_path} does not exist.")
            continue
        
        print(f"\n--- Exploring {split} Split ---")
        classes = os.listdir(split_path)
        class_counts = {}
        for cls in classes:
            cls_path = os.path.join(split_path, cls)
            if os.path.isdir(cls_path):
                num_images = len([f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                class_counts[cls] = num_images
                print(f"  Class '{cls}': {num_images} images")
        
        # Plot distribution
        plt.figure(figsize=(8, 5))
        colors = ['#4f46e5', '#06b6d4', '#f59e0b', '#ef4444']
        plt.bar(class_counts.keys(), class_counts.values(), color=colors[:len(class_counts)])
        plt.title(f"Class Distribution in {split} Set")
        plt.ylabel("Number of Images")
        plt.xlabel("Brain Tumor Type")
        plt.xticks(rotation=15)
        plt.tight_layout()
        plot_path = os.path.join("data", f"{split.lower()}_distribution.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Saved distribution plot to {plot_path}")

if __name__ == "__main__":
    download_data()
    extract_data()
    explore_data()
