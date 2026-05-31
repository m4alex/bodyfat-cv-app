# Body Fat Estimator

A Flutter mobile app that estimates body fat percentage from two smartphone photos. No equipment needed — just a front and side photo. The model runs on-device so nothing leaves your phone.

Built as a senior capstone project at UTRGV by a 4-person team (2025–2026). Achieved ±2% estimation accuracy.

---

## What it does

You take a front-facing and side-facing photo, enter your height and weight, and the app returns an estimated body fat percentage. The whole inference pipeline runs locally on the device via TFLite — no internet required.

---

## Screenshots

| Onboarding | Metadata Input | Results |
|:---:|:---:|:---:|
| ![onboarding](screenshots/onboarding.png) | ![metadata](screenshots/metadata.png) | ![results](screenshots/results.png) |

---

## Tech Stack

- **Flutter** — frontend, all four screens, UI design system
- **TFLite (FFI)** — on-device inference for Android and iOS
- **FastAPI** — Python backend used as a fallback for Flutter Web
- **PyTorch** — model training
- **Export pipeline** — PyTorch → ONNX → TF SavedModel → TFLite

---

## How the model works

The model takes two silhouette images (front + side, 224×224 each) and runs them through a shared MBConv encoder into an MLP regression head that outputs a BF% value.

We used a teacher-student approach to get around the lack of labeled image data. A tabular MLP (the "teacher") was trained on real body measurements from the `bodym` dataset and used to generate pseudo-labels for image records that didn't have ground-truth BF% values. The CV model (the "student") then trained on those pseudo-labels.

Validated with 5-fold grouped cross-validation to prevent the same subject from appearing in both train and validation sets.

---

## Privacy

Only binary silhouettes are used for inference — the app strips color, texture, and facial detail before anything is processed. On mobile, everything runs offline in a sandboxed environment.

---

## Running it

### Mobile
```bash
git clone https://github.com/m4alex/bodyfat-cv-app.git
cd bodyfat-cv-app
flutter pub get
flutter run
```

### FastAPI backend (web fallback only)
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

---

## Demo

[![Watch the demo](screenshots/demo-thumbnail.png)](https://youtu.be/C_K3-EdfhUM)

**Demo:** A short walkthrough of the app for recruiters. Add the thumbnail image at `screenshots/demo-thumbnail.png` (or replace the path with an external image URL).


## Team

| Name | Role |
|---|---|
| **Alexander Manrique Jr.** | Flutter frontend, photo validation pipeline, UI/UX, unit conversion |
| _(Teammate 2)_ | _(role)_ |
| _(Teammate 3)_ | _(role)_ |
| _(Teammate 4)_ | _(role)_ |
