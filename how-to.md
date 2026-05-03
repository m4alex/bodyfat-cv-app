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

## 7. Test exported model behavior

At minimum, compare these outputs on the same images and metadata:

1. PyTorch terminal inference using `run_inference.py`.
2. Backend inference using `frontend_api_server.py`.
3. Flutter Web inference through backend fallback.
4. Android/iOS TFLite inference on-device.

Expected behavior:

- PyTorch and backend should match closely because the backend uses the PyTorch checkpoints.
- TFLite should be close but may drift slightly due to conversion and preprocessing differences.
- Large differences usually indicate a preprocessing mismatch, input shape mismatch, or normalizer/preprocessor JSON mismatch.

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

(Someone else add this section who can test it easily)
