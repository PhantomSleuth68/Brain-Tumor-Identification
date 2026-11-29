# Brain Tumor MRI Classifier

A web app that classifies brain MRI scans into four classes: **glioma**, **meningioma**, **pituitary tumor**, and **no tumor**. It uses transfer learning with MobileNetV2, and is served by a FastAPI backend with a simple upload page. The deployed app runs the model with ONNX Runtime, so it does not need TensorFlow.

> **Educational demo only. Not for medical use or clinical diagnosis.** The model misses many tumors (see Results and Limitations).

## How it works

1. You upload an MRI image on the web page.
2. The page sends it to the FastAPI endpoint `POST /api/predict`.
3. The backend resizes the image to 128×128, runs the ONNX model, and returns the predicted class, confidence, and per-class probabilities.

## Tech stack

- **Language:** Python, plus HTML/CSS/JavaScript for the frontend
- **Training:** TensorFlow/Keras (MobileNetV2, ImageNet-pretrained), scikit-learn, Matplotlib
- **Serving:** FastAPI, Uvicorn, ONNX Runtime, NumPy, Pillow
- **Model export:** tf2onnx (Keras → ONNX)
- **Hosting:** Vercel

## Dataset

[Brain Tumor Classification (MRI)](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet): 2,870 training images and 394 test images across the four classes.

## Models compared

| Approach | Test accuracy | Macro F1 |
|---|---|---|
| Fine-tuned MobileNetV2 (original run) | 55.1% | 50.9% |
| MobileNetV2 with a retrained head (Keras, 6 epochs) | 60.7% | 57.7% |
| **Frozen MobileNetV2 features + logistic regression (final)** | **77.4%** | **74.3%** |

Fine-tuning was unstable on this data and lost to the simpler approach, so the final model keeps MobileNetV2 frozen and trains only a linear classifier on top (`src/train_linear_probe.py`). The regularization strength was chosen using a validation split of the training data only; the test set was used once.

Results from each run are saved in `data/model_comparison.json`. The custom-CNN baseline number (24.1%) there was hard-coded from an earlier run and not recomputed.

![Confusion matrix](data/confusion_matrix.png)

## Engineering notes

- **ONNX export is lossless here.** The ONNX model gives the same prediction as the Keras model on all 394 test images (max probability difference about 2e-5).
- **Image resizing matters.** The model was trained with TensorFlow's bilinear resize. Using Pillow's default resize at serving time dropped test accuracy from 77.4% to 70.0%, so the backend reimplements TensorFlow's resize in NumPy. The full backend path (decode, resize, ONNX) reproduces 77.41% on the test set without TensorFlow installed.

## Limitations (please read)

- **The test set overlaps with the training set.** 259 of the 394 test images have a near-identical copy in the training folder (`src/check_overlap.py`).
  - Accuracy on those 259 images: **98.1%**
  - Accuracy on the 135 images with no near-copy: **37.8%**
  - So 77% overstates how the model performs on genuinely new scans.
- **Glioma recall is low (28%).** Many gliomas are predicted as other classes, and some tumors are predicted as "no tumor".
- The model has not been validated on data from other scanners or hospitals.
- Next step: retrain and evaluate on a deduplicated dataset.

## Run the web app locally

```bash
pip install -r requirements.txt
uvicorn src.backend.main:app --reload --port 8000
```

Then open http://localhost:8000. (The ONNX model is already in `models/`.)

## Retrain the model

```bash
pip install -r requirements-train.txt

python src/eda.py                    # downloads the dataset into data/raw and plots class counts
python src/train_linear_probe.py     # trains the final model -> models/brain_tumor_cnn.keras
python src/export_onnx.py            # converts it -> models/brain_tumor.onnx (used by the app)
python src/check_overlap.py          # accuracy on test images with and without near-copies
```

Optional: `python src/train.py` trains the Keras head (fine-tuning is off by default; enable it with `--fine_tune_epochs N`).

## Deploy on Vercel

1. Push this repo to GitHub.
2. On vercel.com, choose **Add New → Project**, import the repo, and deploy. Vercel detects the FastAPI app through `pyproject.toml`, installs the runtime dependencies, and serves the `public/` folder as the website.

Notes: uploads are limited to 4 MB (Vercel rejects larger request bodies), and the first request after a quiet period may be slow while the function starts.

## API

- `GET /health`: backend and model status
- `POST /api/predict`: upload an image (JPEG, PNG or WebP, max 4 MB) and receive the prediction

## Project structure

```
src/
  eda.py                  download data and plot class distributions
  train.py                Keras transfer-learning training
  train_linear_probe.py   final model (frozen features + logistic regression)
  export_onnx.py          Keras -> ONNX conversion
  check_overlap.py        train/test near-duplicate analysis
  tune.py                 hyperparameter experiment (see note below)
  backend/                FastAPI app (main.py, services.py, schemas.py)
public/                   web page (index.html, styles.css, app.js)
models/                   saved models (.keras for training, .onnx for serving)
data/                     plots, metrics, and result files
pyproject.toml            runtime dependencies and Vercel entrypoint
requirements.txt          runtime dependencies (serving)
requirements-train.txt    training and export dependencies
```

**Known issue:** `tune.py` builds a slightly different model than `train.py`, so its results don't carry over to the final model.

## Disclaimer

This project is for learning and demonstration only. It must not be used to make medical decisions.
