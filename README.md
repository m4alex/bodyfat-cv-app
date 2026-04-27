# Project Documentation — Body Fat Estimation System

## Project Overview
This system provides a high-fidelity computer vision system designed to estimate Body Fat Percentage (BF%) through a private, multi-stage inference pipeline. Unlike traditional models that attempt direct image-to-BF% regression, this system utilizes an intermediate anthropometric stage to enhance interpretability and accuracy. By performing inference locally on the device.

---

## System Architecture

**Input Tensor Specification**

The model consumes a multi-channel tensor representing orthogonal views of the subject:
- **Format**: $224$ x $224$ x $2$
- **Channel 1**: Front-facing binary silhouette.
- **Channel 2**: Side-facing binary silhouette.


**Image Preprocessing: Otsu’s Thresholding**

To isolate the subject from the background, we implement Otsu’s Method, which iterates through all possible threshold values $t$ to minimize the within-class variance, defined as a weighted sum of variances of the two classes:

$$\sigma^2_w(t) = \omega_0(t)\sigma^2_0(t) + \omega_1(t)\sigma^2_1(t)$$

This ensures the binary masks are robust against varying lighting conditions during the silhouette extraction phase.


**Loss Function Logic**

We utilize $L1$ Loss (Mean Absolute Error) for the regression objective:

$$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

Optimization Choice: Unlike $L2$ (MSE), which penalizes outliers quadratically ($x^2$), $L1$ is more robust to "noisy" anthropometric data points. In body fat estimation, biological outliers (e.g., extreme bodybuilding or rare pathologies) could otherwise disproportionately skew the gradient updates.

---

## Data Engineering & Management

**The 'Teacher-Student' Framework**
- **Datasets**: `bodym`, `visualbmi`, `hf_body_measurements`, and `shapy_model_agency`.
- **The Teacher**: A tabular MLP regressor trained on high-fidelity anthropometric measurements (waist, hip, chest circumferences) from the `bodym` dataset.
- **Pseudo-Labeling**: The Teacher predicts BF% for image records that lack ground-truth labels.
- **The Student**: Our CV model is then trained on these pseudo-labels, effectively learning the underlying latent relationship between body shape and fat percentage.

--- 

## Neural Network Architecture

``` Snippet
graph TD
    A[Front Silhouette 224x224] --> C[Shared MBConv Encoder]
    B[Side Silhouette 224x224] --> C
    C --> D[Latent Feature Vector]
    D --> E[MLP Regression Head]
    E --> F[Estimated BF%]
```
**Stage 1**: Shared Encoder (MBConv)
The encoder utilizes Mobile Inverted Bottleneck Convolution (MBConv) blocks. These blocks use depthwise separable convolutions to reduce parameters and FLOPs significantly without sacrificing accuracy.

- Why MBConv? It is optimized for mobile hardware (NPU/GPU) via TFLite, enabling real-time inference on-device.

**Stage 2**: Regression Head (MLP)

The latent features are passed to a Multi-Layer Perceptron:

- **Layers**: Fully connected layers with ReLU activations.

- **Regularization**: A 15% Dropout rate is applied to prevent overfitting to specific body types in the training set.

---
## Robustness & Validation

To ensure the model generalizes across diverse human phenotypes, we implement 5-Fold Grouped Cross-Validation. This ensures that multiple images of the same subject are never split between the training and validation sets, preventing "Data Leakage."

**Statistical Stability Seeds**:
To demonstrate the reproducibility of our results, we report the mean and standard deviation across five distinct random seeds:
- `Seeds: [42, 52, 62, 72, 82]`

---
## The Deployment Pipeline

The project bridges the gap between Python-heavy research and cross-platform mobile deployment through a rigorous conversion workflow:

- **PyTorch**: Initial model training and hyperparameter tuning.

- **ONNX**: Exporting to the Open Neural Network Exchange format for interoperability.

- **TF SavedModel**: Conversion to TensorFlow format.

- **TFLite**: Final quantization and optimization for edge deployment.

**Hybrid Architecture**

- **Android/iOS**: Native TFLite via FFI for low-latency, offline inference.

- **Flutter Web**: Python-based FastAPI fallback, where the silhouette is sent to a secure endpoint for processing.

  ---

## Privacy & Ethical design

The system enforces privacy through a strict local-to-cloud pipeline:

- **Local Pre-processing**: The initial background isolation and silhouette extraction occur entirely on the Edge Device (Mobile/Browser).

- **Identity Masking**: Only binary masks (silhouettes) are used for inference. By stripping away texture, color, and high-frequency facial details, the system effectively anonymizes the user before the data even reaches the shared encoder.

- **Inference Isolation**: In the mobile deployment, the TFLite model runs in a sandboxed environment without requiring an active internet connection, ensuring that sensitive biometric data remains under the user's physical control.
  

