# Project Documentation — Body Fat Estimation System

## Project Overview
This system provides an end-to-end solution for estimating body fat percentage using dual-view computer vision. It consists of a Flutter mobile application for image capture and a PyTorch-based deep learning backend for processing and inference.

---

## Mobile Application Architecture
The frontend is built using Flutter to ensure cross-platform compatibility and a responsive user experience.

### User Workflow
- **Entry Point** — The application launches into a `StartPage` with a clear call-to-action button.
- **Navigation** — Clicking "Click to Continue" pushes the `PhotoPage` onto the navigator stack.
- **Image Selection** — Users provide two distinct perspectives of their body to satisfy the model's multi-view requirements.

### Code Implementation — Image Picking
The `PhotoPage` uses the `image_picker` package to handle camera and gallery interactions.

```dart
// Example of the dual-source picking logic
Future<void> pickFrontImage() async {
  final XFile? image = await picker.pickImage(source: ImageSource.camera);
  if (image != null) {
    setState(() {
      frontImage = File(image.path);
    });
  }
}
```

- **State management** - The UI updates dynamically using `setState` once an image is selected

- **Visual feedback** - The `imageBox` widget displays a camera icon as a placeholder and switches to the actual image preview once the file is available.

---
## Preprocessing Pipeline

Raw images are transformed into standardized silhouettes before being passed to the neural network.

**Computer Vision Logic**
- **Grayscale Conversion** - Reduces the input from three color channels to one to simplify feature extraction.
- **Otsu Threshholding** - Automatically determines the optimal pixel intensity to separate the subject from the background.
- **Input Resolution** - All images are resized to a $224 * 224$ matrix using area-based interpolation.

**Code Implmentation - Channel Stacking**
The model expects a two-channel input consisting of a silhouette and a depth map.

```Python
def make_two_channel_input(mask):
    sil = mask
    depth = mask  # Placeholder for future depth estimation
    stacked = np.stack([sil, depth], axis=0)
    return stacked.astype(np.float32)
```
- **Multi-Channel Tensors** - The `np.stack` operation creates a shape of $(2, 224, 224)$ which mathces the models expected input dimensions.
---

## Neural Network Architecture
**Shared Encoder**
The `SharedEncoder` class extracts high-level spatial features through successive convolutional layers.
- **Convolutional Layers** - Three layers increase the channel depth from $2$ to $64$.
- **Spatial reduction** - Max-pooling layers reduce the resolution to $28 * 28$ while retaining critical features.
- **Feature Embedding** - A final linear layer flattens the output into a $128$-dimensional vector.

**Regression Model**
The `BFRegressionModel` acts as the brain of the system by merging the two perspectives.

```Python
def forward(self, front, side):
    f_embed = self.encoder(front)
    s_embed = self.encoder(side)
    x = torch.cat([f_embed, s_embed], dim=1) # Combine views
    x = torch.relu(self.fc1(x))
    x = self.dropout(x)
    return self.fc_out(torch.relu(self.fc2(x)))
```
- **Feature Concatenation** - Combining the 128-dimensional vectors results in a 256-dimensional input for the regression head.
- **Regularzation** - A 15% dropout rate is applied during training to prevent the model from overfitting on specific pixel patterns.
---

## Training and Optimization 
The model is trained to minimize the difference between the predicted and actual body fat percentages.
- **Objective Function** - The system uses `L1Loss` (Mean Absolute Error) to measure performance in units of percentage points.
- **Optimization** - The Adam optimizer updates the model weights with a learning rate of $0.001$.
- **Artifact Generation** - After training, the state dictionary is saved as a `.pt` file which is later loaded by the inference script.