# Senior Project MHBG - What and How to 

## 1. What is the Project and how it roughly works 

This project estimates body fat percentage from guided front and side body photos plus optional metadata. The current production path is a two-stage pipeline:

1. **Stage 1:** front/side image + optional metadata -> predicted body measurements.
2. **Stage 2:** predicted measurements + optional metadata -> body fat percent

The repository supports offline training, grouped evaluation, repeated-seed evaluation, PyTorch terminal inference, ONNX/TFLite export, Python backend inference, and Flutter frontend testing. Flutter Web uses the backend API because `tflite_flutter` relies on native FFI and cannot compile to web. Android/iOS use TFLite first and fall back to the backend if local assets fail.

---

## 2. Environment setup
### Main training/inference environment

```bash
conda create -n seniorproject python=3.11 -y
conda activate seniorproject
pip install -r requirements.txt
```

If OpenCV fails in Codespaces with `libGL.so.1`, run one of these:

```bash
sudo apt-get update
sudo apt-get install -y libgl1 libglib2.0-0
```

or use headless OpenCV:

```bash
pip uninstall opencv-python -y
pip install opencv-python-headless
```

### ONNX export environment

Use a separate environment for PyTorch -> ONNX export to avoid TensorFlow/ONNX dependency conflicts.

```bash
conda create -n onnx_export python=3.11 -y
conda activate onnx_export
pip install -r requirements-onnx-export.txt
```

### TFLite conversion environment

Use a separate environment for ONNX -> TensorFlow SavedModel -> TFLite conversion.

```bash
conda create -n tflite_convert python=3.10 -y
conda activate tflite_convert
pip install -r requirements-tflite-convert.txt
```

If `onnx2tf` tries to force incompatible TensorFlow versions, install it without dependencies and install the pinned dependencies manually:

```bash
pip install onnx2tf --no-deps
pip install tensorflow==2.15.0 tf-keras==2.15.1 onnx==1.19.1 onnxruntime==1.23.0 onnxsim==0.4.36 onnxoptimizer==0.4.2 opencv-python-headless==4.11.0.86 requests==2.32.5
```

---

## 3. Download and gather data

Dataset files are stored under `datasets/`

### Download all available datasets

```bash
python data/download_data.py --root ./datasets all --resume
```

### Download/check a single dataset

```bash
python data/download_data.py --root ./datasets --dataset bodym --resume
python data/download_data.py --root ./datasets --dataset visualbmi --resume
python data/download_data.py --root ./datasets --dataset hf_body_measurements --resume
```

### Manual/local datasets

Some datasets are gated or manual-download only. Put the archive/file in the generated `uploads/` folder or pass the local path:

```bash
python data/download_data.py \
  --root ./datasets \
  --dataset bodyfat_csv_local \
  --bodyfat_csv_local_path /path/to/bodyfat.csv
```

```bash
python data/download_data.py \
  --root ./datasets \
  --dataset shapy_model_agency \
  --shapy_model_agency_local_zip /path/to/model_agency.zip
```

```bash
python data/download_data.py \
  --root ./datasets \
  --dataset mendeley_body_measurements \
  --mendeley_body_measurements_local /path/to/mendeley_file_or_zip
```

### Check dataset inventory

```bash
python data/check_datasets.py --root ./datasets --dataset all
```

---

## 4. Train the two-stage model

### Standard single run

```bash
python train_two_stage.py \
  --data_root ./datasets \
  --output_dir ./outputs_two_stage_latest \
  --stage1_epochs 20 \
  --stage2_epochs 50 \
  --batch_size 8 \
  --tabular_batch_size 64 \
  --lr 3e-4 \
  --weight_decay 1e-4 \
  --num_workers 0 \
  --tolerance 2.0 \
  --seed 42 \
  --augment_train
```

### With Model Agency auto-download

```bash
python train_two_stage.py \
  --data_root ./datasets \
  --output_dir ./outputs_two_stage_model_agency \
  --stage1_epochs 20 \
  --stage2_epochs 50 \
  --batch_size 8 \
  --tabular_batch_size 64 \
  --lr 3e-4 \
  --weight_decay 1e-4 \
  --num_workers 0 \
  --tolerance 2.0 \
  --seed 42 \
  --augment_train \
  --model_agency_auto_download \
  --model_agency_max_images_per_subject 2
```

### Repeated-seed evaluation

```bash
python train_two_stage.py \
  --data_root ./datasets \
  --output_dir ./outputs_two_stage_latest_repeated \
  --stage1_epochs 20 \
  --stage2_epochs 50 \
  --batch_size 8 \
  --tabular_batch_size 64 \
  --lr 3e-4 \
  --weight_decay 1e-4 \
  --num_workers 0 \
  --tolerance 2.0 \
  --augment_train \
  --seed_list 42,52,62,72,82
```

### Grouped cross-validation

```bash
python train_two_stage.py \
  --data_root ./datasets \
  --output_dir ./outputs_two_stage_latest_cv \
  --stage1_epochs 20 \
  --stage2_epochs 50 \
  --batch_size 8 \
  --tabular_batch_size 64 \
  --lr 3e-4 \
  --weight_decay 1e-4 \
  --num_workers 0 \
  --tolerance 2.0 \
  --augment_train \
  --run_grouped_cv \
  --cv_folds 5 \
  --cv_seed 123 \
  --cv_val_size 0.15 \
  --cv_test_size 0.15
```

## 5. Run PyTorch inference from terminal

Use this before export to verify the checkpoint behavior.

```bash
python run_inference.py \
  --mode two_stage \
  --measurement_checkpoint ./outputs_two_stage_latest/checkpoints/stage1_measurement_model.pt \
  --measurement_normalizer ./outputs_two_stage_latest/artifacts/stage1_measurement_normalizer.json \
  --stage2_checkpoint ./outputs_two_stage_latest/checkpoints/stage2_bf_model.pt \
  --stage2_preprocessor ./outputs_two_stage_latest/artifacts/stage2_tabular_preprocessor.json \
  --front ./inference_images/front1.jpeg \
  --side ./inference_images/side1.jpeg \
  --height_cm 175 \
  --weight_kg 75 \
  --age_years 21 \
  --sex male
```

Side image, height, weight, age, and sex are optional. If side is omitted, the service reuses the front image and reports a warning.

---

## 6. Export to ONNX and TFLite

### Stage 1: PyTorch -> ONNX

Use the ONNX export environment.

```bash
conda activate onnx_export
python export_to_tflite.py \
  --model_kind stage1_measurement \
  --checkpoint ./outputs_two_stage_latest/checkpoints/stage1_measurement_model.pt \
  --export_dir ./outputs_two_stage_latest/export_stage1
```

### Stage 2: PyTorch -> ONNX

```bash
python export_to_tflite.py \
  --model_kind stage2_tabular \
  --checkpoint ./outputs_two_stage_latest/checkpoints/stage2_bf_model.pt \
  --export_dir ./outputs_two_stage_latest/export_stage2
```

### Stage 1: ONNX -> SavedModel -> TFLite

Use the TFLite conversion environment.

```bash
conda activate tflite_convert
onnx2tf \
  -i outputs_two_stage_latest/export_stage1/stage1_measurement.onnx \
  -o outputs_two_stage_latest/export_stage1/saved_model
```

```bash
python - <<'PY'
import tensorflow as tf
converter = tf.lite.TFLiteConverter.from_saved_model(
    'outputs_two_stage_latest/export_stage1/saved_model'
)
tflite_model = converter.convert()
open('outputs_two_stage_latest/export_stage1/stage1_measurement.tflite', 'wb').write(tflite_model)
print('Wrote outputs_two_stage_latest/export_stage1/stage1_measurement.tflite')
PY
```

### Stage 2: ONNX -> SavedModel -> TFLite

```bash
onnx2tf \
  -i outputs_two_stage_latest/export_stage2/stage2_tabular.onnx \
  -o outputs_two_stage_latest/export_stage2/saved_model
```

```bash
python - <<'PY'
import tensorflow as tf
converter = tf.lite.TFLiteConverter.from_saved_model(
    'outputs_two_stage_latest/export_stage2/saved_model'
)
tflite_model = converter.convert()
open('outputs_two_stage_latest/export_stage2/stage2_tabular.tflite', 'wb').write(tflite_model)
print('Wrote outputs_two_stage_latest/export_stage2/stage2_tabular.tflite')
PY
```

### Copy TFLite assets into Flutter

```bash
python tools/copy_tflite_assets.py \
  --outputs_dir ./outputs_two_stage_latest \
  --flutter_app ./mobile_app \
  --stage1_tflite ./outputs_two_stage_latest/export_stage1/stage1_measurement.tflite \
  --stage2_tflite ./outputs_two_stage_latest/export_stage2/stage2_tabular.tflite
```

---

## 7. Test exported model behavior (Note: Modified this, someone check this section and remove this note from the section)

At minimum, compare these outputs on the same images and metadata:

1. PyTorch terminal inference using `run_inference.py`.
2. A side-by-side PyTorch-vs-TFLite numerical comparison using `tools/compare_pytorch_tflite.py`.
3. Backend inference using `frontend_api_server.py`.
4. Flutter Web inference through backend fallback.
5. Android/iOS TFLite inference on-device.

Expected behavior:

- PyTorch and backend should match closely because the backend uses the PyTorch checkpoints.
- PyTorch-vs-TFLite should match closely when both paths use the same Python preprocessing.
- Android/iOS TFLite should be close, but may drift slightly because the Dart preprocessing reimplements the Python OpenCV preprocessing.
- Large differences usually indicate a preprocessing mismatch, input shape mismatch, output shape mismatch, wrong asset version, or normalizer/preprocessor JSON mismatch.

### PyTorch-vs-TFLite numerical comparison

Use this after exporting both `.tflite` files and copying assets into Flutter. The comparison script isolates model-conversion drift because it runs PyTorch and TFLite on the same Python-created tensors.

```bash
python tools/compare_pytorch_tflite.py   --outputs_dir ./outputs_two_stage_latest   --stage1_tflite ./outputs_two_stage_latest/export_stage1/stage1_measurement.tflite   --stage2_tflite ./outputs_two_stage_latest/export_stage2/stage2_tabular.tflite   --front ./inference_images/front1.jpeg   --side ./inference_images/side1.jpeg   --height_cm 175   --weight_kg 75   --age_years 21   --sex male   --out_dir ./outputs_two_stage_latest/artifacts/tflite_comparison
```

The script writes:

- `outputs_two_stage_latest/artifacts/tflite_comparison/pytorch_vs_tflite_comparison.json`
- `outputs_two_stage_latest/artifacts/tflite_comparison/pytorch_vs_tflite_measurements.csv`

Document the result by recording:

- command used
- date and git commit hash
- exported model paths
- normalizer/preprocessor JSON paths
- front/side image paths
- metadata values
- `stage1_normalized_max_abs_diff`
- `stage2_input_vector_max_abs_diff`
- `pytorch_final_bf_percent`
- `tflite_final_bf_percent`
- `final_abs_diff_bf_points`

A practical acceptance rule for the conversion-only test is:

- Stage 2 conversion-only difference should be very small, usually under `0.05` BF percentage points.
- Full two-stage PyTorch-vs-TFLite difference should usually be under `0.25` BF percentage points when using the same Python preprocessing.
- Android/iOS app differences can be larger if the Dart preprocessing does not exactly match OpenCV. If mobile differs by more than about `1.0` BF point from the Python TFLite comparison, investigate preprocessing first.

---

## 8. Run backend API

Common debugging commands

```bash
sudo apt-get update
sudo apt-get install -y libgl1
```

Or

```bash
sudo apt-get install -y libgl1 libglib2.0-0
```

Or

```bash
pip uninstall opencv-python -y
pip install opencv-python-headless
```

Or

```bash
pip uninstall opencv-python -y
pip install opencv-python-headless
sudo apt-get install -y libglib2.0-0
```

Backend API command

```bash
python frontend_api_server.py \
  --outputs_dir ./outputs_two_stage_latest \
  --host 0.0.0.0 \
  --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

In Codespaces, use the forwarded URL for port 8000 instead of `localhost` inside the browser.

---

## 9. Run Flutter Web in Codespaces

Retreive Flutter if need be

```bash
git clone https://github.com/flutter/flutter.git -b stable --depth 1 ~/flutter
echo 'export PATH="$HOME/flutter/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc

flutter --version
flutter config --enable-web
```

Retreive doctor if need be to figure out if any issues exist

```bash
flutter doctor
```

Flutter Web cannot use `tflite_flutter`, so the app must use the backend fallback path.

```bash
cd mobile_app
flutter clean
flutter pub get
flutter run -d web-server \
  --web-hostname 0.0.0.0 \
  --web-port 8080 \
  --dart-define=BF_API_URL=https://(YOUR-CODESPACE)-8000.app.github.dev/predict
```

Forward both ports:

- 8080 for the Flutter web app
- 8000 for the backend API

---

## 10. Run Flutter on Android/iOS

(Someone test the info in this section, I don't have an emulator or know how to set it up so someone else verify the info here and make modifications to this section if needed.)

Flutter Web uses the backend fallback. Android and iOS are the platforms that should use the bundled TFLite assets through `tflite_flutter`.

Before running on a phone or emulator, copy the latest model assets into the app:

```bash
python tools/copy_tflite_assets.py   --outputs_dir ./outputs_two_stage_latest   --flutter_app ./mobile_app   --stage1_tflite ./outputs_two_stage_latest/export_stage1/stage1_measurement.tflite   --stage2_tflite ./outputs_two_stage_latest/export_stage2/stage2_tabular.tflite
```

Then check that these files exist:

```bash
ls -lh mobile_app/assets/ml/
```

Expected files:

- `tflite_manifest.json`
- `stage1_measurement_model.tflite`
- `stage2_bf_model.tflite`
- `stage1_measurement_normalizer.json`
- `stage2_tabular_preprocessor.json`

### Android setup

Android can be run from Windows, macOS, Linux, or Codespaces if the Android SDK and a device/emulator are available.

```bash
cd mobile_app
flutter clean
flutter pub get
flutter doctor -v
flutter devices
```

If `flutter doctor` says the Android toolchain is missing, install Android Studio or the Android command-line tools, then accept licenses:

```bash
flutter doctor --android-licenses
```

Run on Android with TFLite required:

```bash
flutter run -d <ANDROID_DEVICE_ID>   --dart-define=BF_USE_TFLITE=true   --dart-define=BF_REQUIRE_TFLITE=true
```

Use this for a release-like test:

```bash
flutter run -d <ANDROID_DEVICE_ID> --release   --dart-define=BF_USE_TFLITE=true   --dart-define=BF_REQUIRE_TFLITE=true
```

If the app fails with `TFLite inference was required but failed`, do not switch to backend yet. Fix the local TFLite issue first. Common causes are missing assets, stale assets, wrong output tensor shape, Android ABI/device mismatch, or Dart preprocessing producing invalid tensors.

### iOS setup

iOS requires macOS with Xcode. A Windows/Linux/Codespaces machine cannot build or run the iOS target directly.

```bash
cd mobile_app
flutter clean
flutter pub get
cd ios
pod install
cd ..
flutter doctor -v
flutter devices
```

Open the iOS project when signing needs to be configured:

```bash
open ios/Runner.xcworkspace
```

In Xcode:

1. Select `Runner`.
2. Open `Signing & Capabilities`.
3. Select the development team.
4. Confirm the bundle identifier is unique.
5. Select the iPhone or simulator.
6. Run once from Xcode if signing/trust prompts appear.

Run from terminal after signing is configured:

```bash
flutter run -d <IOS_DEVICE_ID>   --dart-define=BF_USE_TFLITE=true   --dart-define=BF_REQUIRE_TFLITE=true
```

Use this for a release-like device test:

```bash
flutter run -d <IOS_DEVICE_ID> --release   --dart-define=BF_USE_TFLITE=true   --dart-define=BF_REQUIRE_TFLITE=true
```

### Confirm that the app actually used TFLite

After running inference in the app, the Results screen should show:

```text
Inference completed • local_tflite
```

or a warning containing:

```text
On-device TFLite inference was used.
```

If it shows `backend`, then the app did not use local TFLite. Re-run with:

```bash
--dart-define=BF_REQUIRE_TFLITE=true
```

That forces the app to fail loudly instead of silently falling back to the backend.

### Android/iOS test checklist

For each run, document:

- platform: Android or iOS
- physical device or emulator/simulator
- OS version
- Flutter version from `flutter --version`
- command used
- git commit hash
- asset file sizes from `ls -lh mobile_app/assets/ml/`
- input metadata
- whether front and side photos were both provided
- displayed inference source
- predicted BF%
- any warnings shown by the app