# Learning Guide: how the Plant Disease Detector works

This guide is written in simple English. Read it next to the code. Every section names the file it explains.

---

## 1. The problem

A farmer takes a photo of a leaf, and we want to say *which plant* it is and *which disease* it has, or that it is healthy. This is an **image classification** problem with 38 classes. For example, `Tomato___Late_blight` means "Tomato plant, Late blight disease".

## 2. The data (`scripts/download_data.py`, `src/plantdx/data.py`)

**PlantVillage** has 54,305 colour photos of single leaves on a plain background. We download a **balanced subset of 250 photos per class**, chosen randomly with a fixed seed so anyone gets the same files. This keeps training possible on a normal laptop CPU.

### The most important idea: leakage-free splitting

PlantVillage often has **several photos of the same physical leaf**, for example a leaf photographed from different angles. Suppose we split the photos randomly. Photo 1 of leaf A could go to *train* and photo 2 of leaf A could go to *test*. The model would then "recognise" a leaf it has already seen, and the test score would look better than it really is. This mistake is called **data leakage**.

PlantVillage includes `leaf-map.json`, which says which leaf each photo belongs to. We use it in three steps:

1. `leaf_key()` turns a file name like `uuid___RS_Erly.B 7557.JPG` into the key `rs_erly.b 7557`.
2. `build_index()` gives every image a **group** (its leaf id). Images without a known leaf get their own unique group.
3. `group_split()` shuffles the **groups**, not the images. For each class it fills test (15 %), then validation (15 %), and puts the rest in train. Because whole groups move together, a leaf never appears in two splits.

`scripts/make_splits.py` ends with an assertion that checks there is no overlap between splits. This is a small automated test of the whole idea.

> **Bug found while building:** camera file names are *not unique across classes*. The same key could point to a Soybean leaf and an Apple leaf. We fixed this by preferring the map entry for the image's own class and by prefixing every group with the class name. The automated overlap check is what caught this bug.

### Transforms (`build_transforms`)

- **Training:** random crop and zoom, horizontal and vertical flips, rotation of ±20°, and colour jitter. This is **data augmentation**. The model sees a slightly different version of each image every epoch, so it learns "what disease looks like" rather than memorising pixels.
- **Evaluation:** a fixed resize to 256 and a centre crop to 224, with no randomness, so the results are repeatable.
- **Normalise** with the ImageNet mean and std, because the pretrained model was trained with those numbers.

## 3. The model (`src/plantdx/model.py`)

### Transfer learning

Training a CNN from zero needs millions of images. Instead we take **MobileNetV3-Large**, which was already trained on ImageNet (1.2 M images, 1,000 classes). Its early layers detect edges, colours and textures, and these are useful for leaves too. We:

1. Load the pretrained weights from a local file (`create_model`).
2. **Remove** the old 1,000-class output layer, called the "head".
3. Add a **new head** with 38 outputs.

**Why MobileNetV3?** It is small (4.25 M parameters, 17 MB) and fast on CPU (about 16 ms per image), so it could run on a phone. A recruiter sees that you thought about **deployment cost**, not only accuracy.

### Two-stage training (`src/plantdx/train.py`)

| Stage | What trains | Learning rate | Why |
|---|---|---|---|
| 1. Head (2 epochs) | only the new head | 1e-3 | The new head starts random. If the whole network trained now, the big random gradients would damage the good pretrained features. |
| 2. Fine-tune (4 epochs) | all layers | 3e-4 | Now the head is reasonable, so we gently adapt the whole network to leaves. |

`set_backbone_trainable()` freezes a layer by setting `requires_grad = False` on its parameters.

Other training choices:

- **AdamW**: the Adam optimizer with proper weight decay, which is a form of regularisation.
- **OneCycleLR**: the learning rate warms up, then slowly goes down. This usually gives faster and more stable training.
- **Label smoothing 0.1**: the target becomes "90 % correct class, 10 % spread over the others" instead of "100 % correct class". This reduces over-confidence and overfitting.
- **Model selection by validation macro-F1**: we save the epoch with the best validation score. We **never** look at the test set during training.

### The training loop (`run_epoch`)

```python
logits = model(x)                 # forward pass: scores for 38 classes
loss = criterion(logits, y)       # cross-entropy: how wrong are we?
optimizer.zero_grad()             # clear old gradients
loss.backward()                   # backprop: gradient of loss for every weight
optimizer.step()                  # update the weights a little
scheduler.step()                  # update the learning rate
```

## 4. Evaluation (`src/plantdx/evaluate.py`)

- **Accuracy** is the percentage of images classified correctly.
- **Macro-F1** is the F1 score computed for each class and then averaged, so every class counts equally. It is better than accuracy when classes are unbalanced. F1 = 2·precision·recall / (precision + recall).
- The **confusion matrix** shows which classes get mixed up. Our top confusion is Tomato late blight → Potato late blight. This makes sense, because it is the *same pathogen*.
- The **confidence gate** answers the question: "If the app says *not sure* when the top probability is below 0.5, what happens?" On the test set, 8.3 % of images are flagged, 34 of the 52 errors are caught, and accuracy on the remaining images is 98.6 %.
- **Latency** is the time for one image on CPU. This matters for a real product.

## 5. Explainability: Grad-CAM (`src/plantdx/gradcam.py`)

The question it answers is: *"Which part of the image made the model say Late blight?"*

1. Run the image forward and keep the **feature maps** of the last convolutional block. These are 960 small 7×7 "detectors".
2. Backpropagate the score of the chosen class to get the **gradient** for each feature map.
3. Average each map's gradient to get **one importance weight per map**.
4. Compute the weighted sum of the maps, then apply ReLU (keep only the positive evidence) and normalise to 0–1.
5. Upsample the 7×7 result to 224×224 and overlay it in colour.

This is useful for debugging. In some gallery images the heatmap is on the **background**, which warns us that the model may partly rely on PlantVillage's photo style. That is an honest limitation you can talk about in interviews.

## 6. Serving (`src/plantdx/predict.py`, `src/plantdx/api.py`)

- The `Predictor` loads the checkpoint once. It stores the class names and image size, so the API cannot use the wrong labels.
- **FastAPI** gives automatic request validation, OpenAPI docs at `/docs`, and type hints with **Pydantic** response models.
- **Lifespan:** the model loads when the server starts. If loading fails, the server still starts, and `/health` reports `model_not_loaded` with a 503 on predict, instead of crashing. This makes it easier to debug in production.
- **Input validation:** the API checks the content type (415), the size limit (413), and whether the file is empty or corrupt (400).
- **Docker:** the image uses a slim Python base and CPU-only PyTorch, runs as a non-root user, and has a `HEALTHCHECK`.

## 7. Engineering quality

- **Tests (`tests/`)** cover the leaf-key parsing, no leakage in splits, stratification, determinism, model shapes, freezing, checkpoint validation, prediction probabilities summing to 1, Grad-CAM output, and every API error code. A tiny random model is used, so the tests run in a few seconds without the dataset.
- **CI (`.github/workflows/ci.yml`)** runs lint and tests on every push.
- **MLflow** logs every run's parameters and metrics (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).
- **Reproducibility:** fixed seeds, the exact split CSVs committed, and all hyper-parameters in `configs/train.yaml`.

## 8. How to improve it (good next steps for you)

1. Train on the full dataset on a free Kaggle or Colab GPU, then compare the metrics with the subset run.
2. Test on **PlantDoc** (real field photos) to measure how much accuracy drops outside the lab.
3. Add **temperature scaling** to calibrate the confidence.
4. Export to **ONNX** and compare the latency.
5. Deploy the demo for free on Hugging Face Spaces and put the link in the README.
