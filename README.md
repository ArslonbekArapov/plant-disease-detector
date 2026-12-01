# 🌿 Plant Disease Detector

**This project uses computer vision to identify 38 plant and disease classes from a photo of a single leaf. You can call it through a REST API or use the web UI, and it shows Grad-CAM heatmaps to explain each prediction.**

The model is a MobileNetV3 fine-tuned with PyTorch on the [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) dataset. It is served with FastAPI, packaged with Docker, tested with pytest, and runs on GitHub Actions CI.

| Test accuracy | Macro-F1 | Test images | CPU latency (batch 1) | Model size |
|:---:|:---:|:---:|:---:|:---:|
| **96.4 %** | **0.963** | 1,442 (held out, never seen in training) | **~16 ms** (p50, 4 threads) | 4.25 M params · 17 MB |

> All numbers come from running the code in this repository (`reports/metrics.json`). The training data and hardware limits are explained in [Results](#results) and [Limitations](#limitations). Please read those sections before you compare these numbers with papers.

![Grad-CAM gallery](docs/images/gradcam_gallery.jpg)

---

## Why this project is more than a tutorial

| Common tutorial | This project |
|---|---|
| Splits the data randomly by image. Several photos of the **same leaf** then end up in both train and test, so the test score is too high. | Splits the data **by physical leaf**, using PlantVillage's `leaf-map.json`. An automated check confirms that no leaf appears in more than one split. |
| Reports a single accuracy number. | Reports macro-F1, a per-class report, a confusion matrix, the most common confusions, and latency. |
| Always returns an answer. | Returns **"not sure"** when confidence is low. At a 0.5 threshold it flags 8.3 % of test images, which catches 34 of the 52 errors. Accuracy on the images it does answer is 98.6 %. |
| Gives no explanation. | Shows a **Grad-CAM** heatmap of where the model looked. |
| Ends in a notebook. | Ships a FastAPI service, a web UI, Docker with a health check, input validation, 25 tests, CI, and MLflow experiment tracking. |

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline: training pipeline"]
        A[PlantVillage<br/>GitHub repo] -->|scripts/download_data.py<br/>250 imgs/class| B[(data/raw/color<br/>9,402 images)]
        B -->|scripts/make_splits.py<br/>group by leaf id| C[train 6,517 / val 1,443 / test 1,442]
        C --> D[plantdx.train<br/>stage 1: head only<br/>stage 2: full fine-tune]
        W[ImageNet weights<br/>MobileNetV3-Large] --> D
        D -->|best val macro-F1| E[(models/best.pt)]
        D -.metrics, params.-> M[(MLflow<br/>sqlite)]
        E --> F[plantdx.evaluate<br/>metrics, confusion matrix]
    end
    subgraph Online["Online: serving"]
        U[Browser UI / curl] -->|POST /predict| G[FastAPI]
        G -->|validate type, size, decode| H[Predictor]
        H -->|resize 256, crop 224, normalise| I[MobileNetV3]
        I -->|softmax top-k| G
        H -->|explain=true| J[Grad-CAM on last block]
        J --> G
    end
    E --> H
```

```
plant-disease-detector/
├── src/plantdx/
│   ├── data.py        # indexing, leaf-grouped split, Dataset, transforms
│   ├── model.py       # timm model, local pretrained weights, checkpoints
│   ├── train.py       # two-stage transfer learning + MLflow logging
│   ├── evaluate.py    # test metrics, confusion matrix, latency, confidence gate
│   ├── predict.py     # Predictor class + CLI
│   ├── gradcam.py     # Grad-CAM implementation (no extra library)
│   ├── api.py         # FastAPI service
│   └── static/index.html  # drag-and-drop web UI
├── scripts/           # download_data.py, make_splits.py, make_figures.py
├── configs/train.yaml # every hyper-parameter used for the reported run
├── data/splits/       # the exact train/val/test file lists (reproducibility)
├── models/            # best.pt (trained model, 17 MB) + history.json
├── reports/           # metrics.json, classification_report.txt
├── tests/             # 25 pytest tests (data, model, API)
├── docs/              # learning guide, interview questions, figures
├── Dockerfile  Makefile  pyproject.toml  requirements*.txt
└── .github/workflows/ci.yml
```

## Quick start

### 1. Run the trained model (no training needed)

```bash
git clone https://github.com/ArslonbekArapov/plant-disease-detector.git
cd plant-disease-detector
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements-dev.txt && pip install -e .

uvicorn plantdx.api:app --port 8000
# open http://localhost:8000 and drop a leaf photo, or see the API docs at http://localhost:8000/docs
```

### 2. With Docker

```bash
docker build -t plant-disease-detector .
docker run -p 8000:8000 plant-disease-detector
```

### 3. API usage

```bash
curl -F "file=@leaf.jpg;type=image/jpeg" "http://localhost:8000/predict?top_k=3"
```

This is a real response for a held-out *Corn (maize) healthy* test image:

```json
{
  "predictions": [
    {"label": "Corn_(maize)___healthy", "plant": "Corn (maize)", "condition": "healthy", "confidence": 0.8012},
    {"label": "Corn_(maize)___Northern_Leaf_Blight", "plant": "Corn (maize)", "condition": "Northern Leaf Blight", "confidence": 0.0404},
    {"label": "Squash___Powdery_mildew", "plant": "Squash", "condition": "Powdery mildew", "confidence": 0.032}
  ],
  "uncertain": false,
  "message": "This Corn (maize) leaf looks healthy.",
  "latency_ms": 57.4,
  "gradcam_png_base64": null
}
```

| Endpoint | Description |
|---|---|
| `GET /` | Web UI (upload, top-3 bars, Grad-CAM) |
| `GET /health` | `{"status": "ok" \| "model_not_loaded", ...}` (used by the Docker HEALTHCHECK) |
| `GET /classes` | The 38 class names |
| `POST /predict?top_k=3&explain=false` | Multipart `file`. Returns top-k, an `uncertain` flag, a message, and an optional Grad-CAM PNG (base64) |

The API returns these errors: `415` for a file type that is not an image, `400` for an empty or corrupt image, `413` for a file over `MAX_UPLOAD_MB` (5 MB by default), and `503` if the model failed to load. The service still starts without a model, so `/health` can report the problem.

The CLI works too: `python -m plantdx.predict leaf.jpg --explain-dir out/`

### 4. Reproduce training and evaluation

```bash
make weights      # ImageNet MobileNetV3 weights (22 MB, GitHub release of timm)
make data         # 250 images per class from PlantVillage, about 170 MB
make splits       # leaf-grouped train/val/test split
make train        # about 20 minutes on a 4-core CPU
make evaluate     # writes reports/ and docs/images/confusion_matrix.png
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs
make test lint
```

## How it works (short version)

1. **Transfer learning.** MobileNetV3-Large already learned edges, textures and shapes from 1.2 M ImageNet photos. We replace its last layer with a new 38-class layer.
2. **Stage 1 (2 epochs):** the backbone is frozen and only the new head trains, at LR 1e-3. This stops large random gradients from the new head from damaging the pretrained features.
3. **Stage 2 (4 epochs):** every layer trains at LR 3e-4 with a one-cycle schedule, AdamW, label smoothing of 0.1, and augmentation (random crop, flips, rotation, colour jitter).
4. The checkpoint with the best **validation macro-F1** is kept. The test set is used **once**, at the end.
5. **Grad-CAM** weights the last convolutional feature maps by the gradient of the predicted class. This shows which regions pushed the model toward its answer.

For a beginner-friendly walkthrough of the code, see **[docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md)**.

## Results

**Setup actually used:** 4-core CPU, no GPU, 6 epochs in 20 minutes. The data is a class-balanced subset of **250 images per class** (9,402 of the 54,305 colour images, chosen with seed 42). Splits are 70/15/15 **grouped by leaf**. 73 % of the images have a known leaf id. The rest are treated as separate leaves.

| Metric (held-out test set, 1,442 images) | Value |
|---|---|
| Accuracy | 0.9639 |
| Macro-F1 | 0.9629 |
| Weighted-F1 | 0.9639 |
| Worst class F1 | Potato healthy 0.870 (only 24 test images), Tomato early blight 0.883, Tomato late blight 0.892 |
| Confidence gate (< 0.5 → "not sure") | 8.3 % flagged, 34 of 52 errors caught, 98.6 % accuracy on answered images |
| CPU latency, batch 1, 224×224 | p50 15.8 ms, p95 20.5 ms (PyTorch eager, 4 threads, model only) |

![Training curves](docs/images/training_curves.png)

**Most common confusions.** These make sense biologically, because they look similar:
Corn *Northern leaf blight* → *Cercospora / gray leaf spot* (5), Tomato *late blight* → Potato *late blight* (3, the same pathogen *Phytophthora infestans*), Peach *bacterial spot* → *healthy* (3), and Tomato *early* ↔ *late blight*.

![Confusion matrix](docs/images/confusion_matrix.png)

The full per-class numbers are in [`reports/classification_report.txt`](reports/classification_report.txt), and the raw metrics are in [`reports/metrics.json`](reports/metrics.json).

## Limitations

These are listed honestly, because recruiters and reviewers will ask about them.

- **Lab photos.** PlantVillage images show one leaf on a plain background under controlled light. Published work shows that models trained on PlantVillage lose a lot of accuracy on real field photos. **Expect lower accuracy on phone photos from a farm.** The Grad-CAM gallery also shows that the model sometimes looks at the background. This hints that it partly uses the dataset's photography style as a shortcut.
- **Subset and short training.** Training used 17 % of the dataset for 6 epochs on a CPU. Using the full dataset and a GPU would likely raise the scores, but **this has not been measured here.**
- **Closed set.** The model only knows these 38 classes. The low-confidence flag helps (random noise is flagged as "uncertain"), but it is **not** a real out-of-distribution detector.
- **Confidence values are on the low side** (often 75–95 % for correct answers). This comes from label smoothing, so calibration was not tuned.
- The Docker image was built and its `/health` and `/predict` were tested in a container. The size of the CPU-only image was not measured.

## Ideas for improvement

- Train on the full 54k images on a free Colab or Kaggle GPU, and compare EfficientNet-B0 with ConvNeXt-Tiny.
- Test on a real field dataset (e.g. PlantDoc) to measure the gap between lab and field photos. Then fine-tune with background augmentation or segmentation.
- Calibrate with temperature scaling, and add a proper OOD detector (e.g. energy score).
- Export to ONNX or TorchScript, quantise to INT8, and build a mobile/offline version.
- Deploy the demo to a free host (Hugging Face Spaces, Render).

## Tech stack

Python 3.12 · PyTorch · torchvision · timm · scikit-learn · FastAPI · Uvicorn · Pydantic · MLflow · Matplotlib · pytest · Ruff · Docker · GitHub Actions

## Learning material

- [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md): how each part works, in simple English
- [docs/INTERVIEW_QUESTIONS.md](docs/INTERVIEW_QUESTIONS.md): interview questions with answers, plus practice exercises

## Data and license

- Code: [MIT](LICENSE)
- Dataset: PlantVillage, Hughes & Salathé (2015), *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, arXiv:1511.08060. The images come from [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset) (CC BY-SA 3.0). Images are **not** stored in this repository. Only the file lists in `data/splits/` are included.
- Pretrained weights: `mobilenetv3_large_100` ImageNet weights from [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0).
- The trained model `models/best.pt` is derived from the data above.

*Research and learning project. This is not an agronomic diagnosis tool.*
