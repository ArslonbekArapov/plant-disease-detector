# Interview Questions: Plant Disease Detector

Practice answering these out loud. Short model answers are given, so try first and then compare.

## About this project

**1. Walk me through your project in 60 seconds.**
I built a leaf disease classifier for 38 plant/disease classes. I fine-tuned an ImageNet MobileNetV3 on a balanced, leaf-grouped subset of PlantVillage in two stages. It reached 96.4 % accuracy and 0.963 macro-F1 on 1,442 held-out images, using CPU only. I serve it with FastAPI and a web UI. It returns Grad-CAM heatmaps and a "not sure" flag for low-confidence inputs, and it is packaged with Docker, tested with pytest, and runs on CI.

**2. Why did you split by leaf instead of randomly?**
PlantVillage has several photos of the same leaf. With a random split, near-identical images end up in both train and test, which inflates the test score through data leakage. Grouping by leaf id gives an honest estimate.

**3. Your test accuracy is 96 %. Would it be 96 % on a farmer's phone photo?**
No. PlantVillage photos are taken in a lab on plain backgrounds. Field photos have clutter, many leaves and different light, and published results show large drops. I would measure this on a field dataset like PlantDoc and then improve the model with background augmentation, segmentation or field data.

**4. Why MobileNetV3 and not ResNet-50 or a ViT?**
It is small (4.25 M parameters) and fast on CPU (about 16 ms), which fits a mobile or edge use case and my CPU-only training budget. A bigger model might gain a little accuracy at a much higher cost. That is the next experiment I would run.

**5. Why two-stage training?**
The new head starts random, so its large gradients could destroy the pretrained features. Training the head first and then fine-tuning everything with a lower learning rate is more stable.

**6. What does label smoothing do, and what side effect did you see?**
It replaces one-hot targets with 0.9/0.1-spread targets, which reduces over-confidence and overfitting. The side effect is that correct predictions often show 75–95 % confidence instead of about 99 %, so the confidence values need calibration before you can read them as probabilities.

**7. Explain Grad-CAM.**
Grad-CAM takes the gradient of the class score with respect to the last conv feature maps and averages it per map to get weights. It then computes the weighted sum of the maps, applies ReLU and upsamples. The result shows the regions that support the class.

**8. What did Grad-CAM tell you about your model?**
Sometimes the model looks at the background. This hints at shortcut learning from the dataset's photography setup, which is a known PlantVillage issue.

**9. Why macro-F1 and not only accuracy?**
Macro-F1 weights every class equally, so a weak rare class (for example Potato healthy, with 24 test images) cannot hide behind the common classes.

**10. How does your API handle bad input?**
It returns 415 for the wrong content type, 413 for files over the size limit, and 400 for empty or corrupt images. If the model failed to load, it returns 503, and `/health` reports the status. Uploads are read with a size cap, so a huge file cannot fill memory.

**11. How would you scale this to 1,000 requests per second?**
I would run several Uvicorn workers or containers behind a load balancer and batch requests on a GPU, or export to ONNX Runtime or TensorRT. I would also cache the model in memory, autoscale on latency, and monitor the input data for drift.

**12. How would you know if the model gets worse in production?**
I would log the prediction confidence and class distribution, alert when they shift, collect user feedback or expert labels for a sample of requests, and re-evaluate regularly.

## General ML / CV questions

13. What is transfer learning, and when does it fail? (It fails when the source and target domains are very different.)
14. Batch norm: what is the difference between train mode and eval mode, and why does `model.eval()` matter?
15. What is overfitting? How do the curves in `docs/images/training_curves.png` show it, or show that it is absent?
16. Precision versus recall: in disease detection, which mistake costs more?
17. Why normalise with the ImageNet mean and std?
18. What is the difference between `torch.no_grad()` and `torch.inference_mode()`?
19. What is a learning-rate schedule, and why use OneCycle or cosine?
20. How would you handle class imbalance if you used the full dataset? (Weighted loss, a weighted sampler, focal loss, and macro metrics.)

## Practical exercises

1. **Full-data run:** set `--per-class 0` in `download_data.py`, train on a free Kaggle GPU, and update the README table. Did macro-F1 change?
2. **Leakage experiment:** write a random image-level split and train again. Compare the test scores and explain the difference.
3. **Model comparison:** change `arch` to `efficientnet_b0` (the weights are on the same timm GitHub release) and compare accuracy, latency and size in one table.
4. **Calibration:** implement temperature scaling on the validation set, then report the Expected Calibration Error before and after.
5. **ONNX export:** export `best.pt` with `torch.onnx.export`, run it with `onnxruntime`, and compare the latency.
6. **Field test:** take 20 photos of real leaves (from a park, a market or your home). How many does the model get right? How many does it flag as "not sure"?
7. **Deployment:** deploy the Docker image to Hugging Face Spaces or Render and add the live link to the README.
