import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';
import 'inference_api.dart';

class LocalTfliteInference {
  static const String manifestAsset = 'assets/ml/tflite_manifest.json';
  static const String stage1ModelAsset = 'assets/ml/stage1_measurement_model.tflite';
  static const String stage2ModelAsset = 'assets/ml/stage2_bf_model.tflite';
  static const String stage1NormalizerAsset = 'assets/ml/stage1_measurement_normalizer.json';
  static const String stage2PreprocessorAsset = 'assets/ml/stage2_tabular_preprocessor.json';

  Future<bool> isAvailable() async {
    try {
      await rootBundle.loadString(manifestAsset);
      await rootBundle.load(stage1ModelAsset);
      await rootBundle.load(stage2ModelAsset);
      await rootBundle.loadString(stage1NormalizerAsset);
      await rootBundle.loadString(stage2PreprocessorAsset);
      return true;
    } catch (_) {
      return false;
    }
  }

  Future<InferenceResult> predict({
    required File frontImage,
    File? sideImage,
    double? heightCm,
    double? weightKg,
    double? ageYears,
    String? sex,
  }) async {
    if (!await isAvailable()) {
      throw StateError('TFLite assets are not bundled.');
    }

    final normalizerJson = jsonDecode(await rootBundle.loadString(stage1NormalizerAsset)) as Map<String, dynamic>;
    final preprocessorJson = jsonDecode(await rootBundle.loadString(stage2PreprocessorAsset)) as Map<String, dynamic>;

    final frontInput = _preprocessImage(await frontImage.readAsBytes());
    final usedSideFallback = sideImage == null;
    final sideInput = sideImage == null ? frontInput : _preprocessImage(await sideImage.readAsBytes());
    final meta = _buildMetadata(heightCm, weightKg, ageYears, sex);

    final stage1 = await Interpreter.fromAsset(stage1ModelAsset);
    final stage2 = await Interpreter.fromAsset(stage2ModelAsset);

    try {
      stage1.allocateTensors();
      stage2.allocateTensors();

      final stage1Inputs = _buildStage1Inputs(stage1, frontInput, sideInput, meta);
      final stage1OutLen = (normalizerJson['target_names'] as List).length;
      final stage1Output = List.generate(1, (_) => List.filled(stage1OutLen, 0.0));
      stage1.runForMultipleInputs(stage1Inputs, {0: stage1Output});

      final measurements = _inverseNormalize(stage1Output[0], normalizerJson);
      final cleanedMeasurements = _sanitizeMeasurements(
        measurements,
        fallbackHeightCm: heightCm,
        fallbackWeightKg: weightKg,
      );

      final stage2Features = _buildStage2FeatureDict(
        cleanedMeasurements,
        ageYears: ageYears,
        sexCode: _sexCode(sex),
      );
      final stage2Vector = _transformStage2(stage2Features, preprocessorJson);
      final stage2Input = _shapeStage2Input(stage2, stage2Vector);
      final stage2Output = List.generate(1, (_) => List.filled(1, 0.0));
      stage2.run(stage2Input, stage2Output);

      final warnings = <String>[];
      if (usedSideFallback) {
        warnings.add('Your side photo is missing, so the app reused the front photo. Accuracy may be lower.');
      }
      if (heightCm == null || weightKg == null || sex == null) {
        warnings.add('You did not provide all optional data, so the app must estimate more values. Accuracy may be lower.');
      }
      warnings.add('On-device TFLite inference was used.');

      return InferenceResult(
        bodyFatPercent: (stage2Output[0][0] as num).toDouble(),
        predictedMeasurements: cleanedMeasurements.map((k, v) => MapEntry(k, v.isFinite ? v : null)),
        stage2Features: stage2Features.map((k, v) => MapEntry(k, v.isFinite ? v : null)),
        qualityReport: const {'source': 'local_tflite'},
        warnings: warnings,
        usedSideFallback: usedSideFallback,
        errorMessage: null,
        inferenceSource: 'local_tflite',
      );
    } finally {
      stage1.close();
      stage2.close();
    }
  }

  List<Object> _buildStage1Inputs(
    Interpreter interpreter,
    List<List<List<double>>> front,
    List<List<List<double>>> side,
    List<double> meta,
  ) {
    final inputCount = interpreter.getInputTensors().length;
    final inputs = <Object>[];
    inputs.add(_shapeImageInput(interpreter.getInputTensor(0).shape, front));
    inputs.add(_shapeImageInput(interpreter.getInputTensor(1).shape, side));
    if (inputCount >= 3) {
      inputs.add(_shapeMetaInput(interpreter.getInputTensor(2).shape, meta));
    }
    return inputs;
  }

  Object _shapeImageInput(List<int> shape, List<List<List<double>>> chw) {
    if (shape.length == 4 && shape[1] == 2) {
      return [chw]; // [1, 2, 224, 224]
    }
    if (shape.length == 4 && shape[3] == 2) {
      final hwc = List.generate(224, (y) {
        return List.generate(224, (x) => [chw[0][y][x], chw[1][y][x]]);
      });
      return [hwc]; // [1, 224, 224, 2]
    }
    return [chw];
  }

  Object _shapeMetaInput(List<int> shape, List<double> meta) {
    if (shape.length == 1) {
      return meta;
    }
    return [meta];
  }

  Object _shapeStage2Input(Interpreter interpreter, List<double> vector) {
    final shape = interpreter.getInputTensor(0).shape;
    if (shape.length == 1) {
      return vector;
    }
    return [vector];
  }

  List<List<List<double>>> _preprocessImage(List<int> bytes) {
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw StateError('Could not decode image for TFLite preprocessing.');
    }
    final resized = img.copyResize(decoded, width: 224, height: 224, interpolation: img.Interpolation.average);
    final gray = List<double>.filled(224 * 224, 0.0);
    for (var y = 0; y < 224; y++) {
      for (var x = 0; x < 224; x++) {
        final p = resized.getPixel(x, y);
        final value = (0.299 * p.r + 0.587 * p.g + 0.114 * p.b).roundToDouble();
        gray[y * 224 + x] = value;
      }
    }

    final threshold = _otsuThreshold(gray);
    var mask = gray.map((v) => v > threshold ? 1.0 : 0.0).toList();
    final positives = mask.where((v) => v > 0.5).length;
    if ((mask.length - positives) < positives) {
      mask = mask.map((v) => v > 0.5 ? 0.0 : 1.0).toList();
    }
    mask = _morphClose(_morphOpen(mask, 224, 224), 224, 224);

    final depthFlat = _distanceTransform(mask, 224, 224);
    final mask2d = List.generate(224, (y) => List.generate(224, (x) => mask[y * 224 + x]));
    final depth2d = List.generate(224, (y) => List.generate(224, (x) => depthFlat[y * 224 + x] * mask[y * 224 + x]));
    return [mask2d, depth2d];
  }

  double _otsuThreshold(List<double> gray) {
    final hist = List<int>.filled(256, 0);
    for (final v in gray) {
      hist[v.clamp(0, 255).round()] += 1;
    }
    final total = gray.length;
    var sum = 0.0;
    for (var i = 0; i < 256; i++) {
      sum += i * hist[i];
    }
    var sumB = 0.0;
    var wB = 0;
    var maxVar = -1.0;
    var threshold = 0;
    for (var t = 0; t < 256; t++) {
      wB += hist[t];
      if (wB == 0) continue;
      final wF = total - wB;
      if (wF == 0) break;
      sumB += t * hist[t];
      final mB = sumB / wB;
      final mF = (sum - sumB) / wF;
      final between = wB * wF * math.pow(mB - mF, 2).toDouble();
      if (between > maxVar) {
        maxVar = between;
        threshold = t;
      }
    }
    return threshold.toDouble();
  }

  List<double> _morphOpen(List<double> input, int w, int h) => _dilate(_erode(input, w, h), w, h);
  List<double> _morphClose(List<double> input, int w, int h) => _erode(_dilate(input, w, h), w, h);

  List<double> _erode(List<double> input, int w, int h) {
    final out = List<double>.filled(input.length, 0.0);
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        var keep = true;
        for (var dy = -2; dy <= 2 && keep; dy++) {
          for (var dx = -2; dx <= 2; dx++) {
            final xx = x + dx;
            final yy = y + dy;
            if (xx < 0 || xx >= w || yy < 0 || yy >= h || input[yy * w + xx] < 0.5) {
              keep = false;
              break;
            }
          }
        }
        out[y * w + x] = keep ? 1.0 : 0.0;
      }
    }
    return out;
  }

  List<double> _dilate(List<double> input, int w, int h) {
    final out = List<double>.filled(input.length, 0.0);
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        var any = false;
        for (var dy = -2; dy <= 2 && !any; dy++) {
          for (var dx = -2; dx <= 2; dx++) {
            final xx = x + dx;
            final yy = y + dy;
            if (xx >= 0 && xx < w && yy >= 0 && yy < h && input[yy * w + xx] > 0.5) {
              any = true;
              break;
            }
          }
        }
        out[y * w + x] = any ? 1.0 : 0.0;
      }
    }
    return out;
  }

  List<double> _distanceTransform(List<double> mask, int w, int h) {
    const inf = 1e9;
    final dist = List<double>.filled(mask.length, inf);
    for (var i = 0; i < mask.length; i++) {
      if (mask[i] < 0.5) dist[i] = 0.0;
    }
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        final i = y * w + x;
        if (dist[i] == 0.0) continue;
        if (x > 0) dist[i] = math.min(dist[i], dist[i - 1] + 1.0);
        if (y > 0) dist[i] = math.min(dist[i], dist[i - w] + 1.0);
        if (x > 0 && y > 0) dist[i] = math.min(dist[i], dist[i - w - 1] + 1.4142);
        if (x + 1 < w && y > 0) dist[i] = math.min(dist[i], dist[i - w + 1] + 1.4142);
      }
    }
    for (var y = h - 1; y >= 0; y--) {
      for (var x = w - 1; x >= 0; x--) {
        final i = y * w + x;
        if (dist[i] == 0.0) continue;
        if (x + 1 < w) dist[i] = math.min(dist[i], dist[i + 1] + 1.0);
        if (y + 1 < h) dist[i] = math.min(dist[i], dist[i + w] + 1.0);
        if (x + 1 < w && y + 1 < h) dist[i] = math.min(dist[i], dist[i + w + 1] + 1.4142);
        if (x > 0 && y + 1 < h) dist[i] = math.min(dist[i], dist[i + w - 1] + 1.4142);
      }
    }
    final maxVal = dist.where((v) => v.isFinite && v < inf).fold<double>(0.0, math.max);
    if (maxVal <= 1e-8) return List<double>.filled(mask.length, 0.0);
    return dist.map((v) => v >= inf ? 0.0 : (v / maxVal).clamp(0.0, 1.0).toDouble()).toList();
  }

  List<double> _buildMetadata(double? h, double? w, double? age, String? sex) {
    final bmi = (h != null && h > 0 && w != null && w > 0) ? w / math.pow(h / 100.0, 2).toDouble() : null;
    return [
      h == null ? 0.0 : h / 250.0,
      w == null ? 0.0 : w / 250.0,
      bmi == null ? 0.0 : bmi / 70.0,
      age == null ? 0.0 : age / 100.0,
      _sexCode(sex),
    ];
  }

  double _sexCode(String? sex) {
    final s = (sex ?? '').trim().toLowerCase();
    if (s == 'male' || s == 'm' || s == 'man' || s == '1') return 1.0;
    if (s == 'female' || s == 'f' || s == 'woman' || s == '0' || s == '2') return 0.0;
    return -1.0;
  }

  Map<String, double> _inverseNormalize(List<double> predNorm, Map<String, dynamic> normalizerJson) {
    final names = (normalizerJson['target_names'] as List).map((e) => e.toString()).toList();
    final means = (normalizerJson['means'] as List).map((e) => (e as num).toDouble()).toList();
    final stds = (normalizerJson['stds'] as List).map((e) => (e as num).toDouble()).toList();
    final out = <String, double>{};
    for (var i = 0; i < names.length; i++) {
      out[names[i]] = predNorm[i] * stds[i] + means[i];
    }
    return out;
  }

  Map<String, double> _sanitizeMeasurements(Map<String, double> measurements, {double? fallbackHeightCm, double? fallbackWeightKg}) {
    final out = Map<String, double>.from(measurements);
    if (fallbackHeightCm != null && fallbackHeightCm > 0) out['height'] = fallbackHeightCm;
    if (fallbackWeightKg != null && fallbackWeightKg > 0) out['weight'] = fallbackWeightKg;
    final ranges = <String, List<double>>{
      'height': [120, 230],
      'weight': [30, 250],
      'chest': [60, 180],
      'waist': [45, 180],
      'hip': [60, 190],
      'neck': [20, 60],
      'abdomen': [50, 200],
      'thigh': [30, 100],
    };
    for (final entry in ranges.entries) {
      final value = out[entry.key];
      if (value != null && value.isFinite) {
        out[entry.key] = value.clamp(entry.value[0], entry.value[1]).toDouble();
      }
    }
    return out;
  }

  Map<String, double> _buildStage2FeatureDict(Map<String, double> m, {double? ageYears, required double sexCode}) {
    final height = m['height'] ?? double.nan;
    final weight = m['weight'] ?? double.nan;
    final waist = m['waist'] ?? double.nan;
    final hip = m['hip'] ?? double.nan;
    final bmi = height.isFinite && weight.isFinite && height > 0 ? weight / math.pow(height / 100.0, 2).toDouble() : double.nan;
    return {
      'height': height,
      'weight': weight,
      'bmi': bmi,
      'chest': m['chest'] ?? double.nan,
      'waist': waist,
      'hip': hip,
      'neck': m['neck'] ?? double.nan,
      'abdomen': m['abdomen'] ?? double.nan,
      'thigh': m['thigh'] ?? double.nan,
      'whr': waist.isFinite && hip.isFinite && hip > 0 ? waist / hip : double.nan,
      'whtr': waist.isFinite && height.isFinite && height > 0 ? waist / height : double.nan,
      'age': ageYears ?? double.nan,
      'sex_code': sexCode,
    };
  }

  List<double> _transformStage2(Map<String, double> features, Map<String, dynamic> preprocessorJson) {
    final names = (preprocessorJson['feature_names'] as List).map((e) => e.toString()).toList();
    final medians = (preprocessorJson['medians'] as List).map((e) => (e as num).toDouble()).toList();
    final means = (preprocessorJson['means'] as List).map((e) => (e as num).toDouble()).toList();
    final stds = (preprocessorJson['stds'] as List).map((e) => (e as num).toDouble()).toList();
    final out = <double>[];
    for (var i = 0; i < names.length; i++) {
      final raw = features[names[i]];
      final filled = raw == null || !raw.isFinite ? medians[i] : raw;
      out.add((filled - means[i]) / stds[i]);
    }
    return out;
  }
}