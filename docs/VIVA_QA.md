# FloraGuard AI — Viva Questions & Answers

1. **Why did you select MobileNetV2 over heavier CNNs like VGG16 or ResNet50?**  
   MobileNetV2 uses depthwise separable convolutions and inverted residual blocks with linear bottlenecks, cutting parameter count and FLOPs dramatically while preserving high accuracy on fine-grained leaf textures — making it ideal for laptops, edge devices, and mobile inference via TFLite.

2. **How did you prevent data leakage between training, validation, and test sets?**  
   Before any augmentation or splitting, every image is hashed using SHA-256 (exact duplicates removed) and perceptual hashing (`pHash` near-duplicates assigned a shared `group_id`). Our splitter (`scripts/split_dataset.py`) guarantees no `group_id` ever crosses the 70/15/15 train/val/test boundary.

3. **Why is MobileNetV2 normalization applied outside the model graph?**  
   To prevent double normalization (`x / 255` followed by `x / 127.5 - 1.0`), both the `tf.data` training loader and the inference engine invoke a single canonical transformation `(x / 127.5) - 1.0` mapping `[0, 255]` → `[-1, 1]`. This keeps Keras, TFLite, ONNX, and Grad-CAM inputs mathematically identical.

4. **Why do you keep Batch Normalization layers frozen initially during Stage 2 fine-tuning?**  
   Unfreezing pretrained BatchNorm layers with small batch sizes and fine-tuning learning rates can destabilize their ImageNet running mean/variance statistics and degrade generalization. Keeping them frozen stabilizes gradient adaptation of convolutional weights.

5. **How does your Grad-CAM implementation work?**  
   Using `tf.GradientTape`, it computes gradients of the target class score with respect to the feature maps of MobileNetV2's last convolutional activation layer (`out_relu`), global-average-pools those gradients to weight each channel, applies ReLU to keep positive attributions, normalizes to `[0, 1]`, and blends with the original leaf image.

6. **Is Grad-CAM a disease severity measurement?**  
   No. Grad-CAM visualizes which spatial regions influenced the classification score. Similarly, classification confidence is never used as severity. Our optional HSV severity estimator is explicitly labeled *experimental* because no annotated lesion-segmentation ground truth is bundled.

7. **How does the Weighted FedAvg aggregator work in your Federated Learning extension?**  
   Each participating simulated client trains locally on its isolated CSV partition and returns updated parameters $W_k$ plus sample count $n_k$. The server validates layer counts, shapes, and finiteness (no NaN/Inf) and computes $W_{\text{global}} = \sum (n_k W_k) / \sum n_k$.

8. **Does Federated Learning guarantee complete privacy?**  
   No — especially in local academic simulation. While raw images remain inside separate client partitions, model weight updates can still leak information via gradient inversion or membership inference without cryptographic secure aggregation and formally accounted differential privacy.

9. **Why might a real field photograph produce lower confidence than PlantVillage?**  
   Domain shift: PlantVillage images were captured on controlled, uniform laboratory backgrounds with single centered leaves. Real field photos (like PlantDoc) introduce complex backgrounds, occlusion, harsh sunlight, soil, and multiple leaves.

10. **What happens when someone uploads a blurry photo or a non-leaf image?**  
    Image-quality screening checks blur (Laplacian variance), brightness, contrast, resolution, and HSV vegetation coverage. Combined with confidence thresholding and normalized softmax entropy, uncertain uploads trigger an explicit warning instead of forcing a confident diagnosis.
