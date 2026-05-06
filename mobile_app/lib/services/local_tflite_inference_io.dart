import 'dart:convert';
import 'dart:io' show Platform;
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

import 'inference_result.dart';

class LocalTfliteInference {
  static const String manifestAsset = 'assets/ml/tflite_manifest.json';
  static const String stage1ModelAsset = 'assets/ml/stage1_measurement_model.tflite';
  static const String stage2ModelAsset = 'assets/ml/stage2_bf_model.tflite';
  static const String stage1NormalizerAsset = 'assets/ml/stage1_measurement_normalizer.json';
  static const String stage2PreprocessorAsset = 'assets/ml/stage2_tabular_preprocessor.json';

  Future<bool> isAvailable() async {
    if (!Platform.isAndroid && !Platform.isIOS) {
      return false;
    }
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
    required XFile frontImage,
    XFile? sideImage,
    double? heightCm,
    double? weightKg,
    double? ageYears,
    String? sex,
  }) async {
    if (!await isAvailable()) {
      throw StateError('TFLite assets are not bundled for this platform.');
    }

    final normalizerJson = jsonDecode(await rootBundle.loadString(stage1NormalizerAsset)) as Map<String, dynamic>;
    final preprocessorJson = jsonDecode(await rootBundle.loadString(stage2PreprocessorAsset)) as Map<String, dynamic>;

    final frontInput = _preprocessImage(await frontImage.readAsBytes());
    final usedSideFallback = sideImage == null;
    final sideInput = sideImage == null ? frontInput : _preprocessImage(await sideImage.readAsBytes());
    final meta = _buildMetadata(heightCm, weightKg, ageYears, sex);

    final options = InterpreterOptions()..threads = math.min(4, math.max(1, Platform.numberOfProcessors));
    final stage1 = await Interpreter.fromAsset(stage1ModelAsset, options: options);
    final stage2 = await Interpreter.fromAsset(stage2ModelAsset, options: options);

    try {
      stage1.allocateTensors();
      stage2.allocateTensors();

      final stage1Inputs = _buildStage1Inputs(stage1, frontInput, sideInput, meta);
      final stage1Output = _zerosLikeTensor(stage1.getOutputTensor(0).shape);
      stage1.runForMultipleInputs(stage1Inputs, {0: stage1Output});

      final stage1Flat = _flattenTensor(stage1Output);
      final stage1OutLen = _targetNames(normalizerJson).length;
      if (stage1Flat.length < stage1OutLen) {
        throw StateError('Stage-1 TFLite output had ${stage1Flat.length} values, expected at least $stage1OutLen.');
      }

      final measurements = _inverseNormalize(stage1Flat.take(stage1OutLen).toList(), normalizerJson);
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
      final stage2Output = _zerosLikeTensor(stage2.getOutputTensor(0).shape);
      stage2.run(stage2Input, stage2Output);
      final stage2Flat = _flattenTensor(stage2Output);
      if (stage2Flat.isEmpty) {
        throw StateError('Stage-2 TFLite output was empty.');
      }

      final warnings = <String>[];
      if (usedSideFallback) {
        warnings.add('Your side photo is missing, so the app reused the front photo. Accuracy may be lower.');
      }
      if (heightCm == null || weightKg == null || sex == null) {
        warnings.add('You did not provide all optional data, so the app must estimate more values. Accuracy may be lower.');
      }
      warnings.add('On-device TFLite inference was used.');

      return InferenceResult(
        bodyFatPercent: stage2Flat.first,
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
    final imageInputs = <Object>[
      _shapeImageInput(interpreter.getInputTensor(0).shape, front),
      _shapeImageInput(interpreter.getInputTensor(1).shape, side),
    ];
    if (interpreter.getInputTensors().length >= 3) {
      imageInputs.add(_shapeMetaInput(interpreter.getInputTensor(2).shape, meta));
    }
    return imageInputs;
  }

  Object _shapeImageInput(List<int> shape, List<List<List<double>>> chw) {
    final h = chw[0].length;
    final w = chw[0][0].length;
    if (shape.length == 4 && shape[1] == 2) {
      return [chw];
    }
    if (shape.length == 4 && shape[3] == 2) {
      final hwc = List.generate(h, (y) => List.generate(w, (x) => [chw[0][y][x], chw[1][y][x]]));
      return [hwc];
    }
    if (shape.length == 3 && shape[0] == 2) {
      return chw;
    }
    return [chw];
  }

  Object _shapeMetaInput(List<int> shape, List<double> meta) => shape.length == 1 ? meta : [meta];

  Object _shapeStage2Input(Interpreter interpreter, List<double> vector) {
    final shape = interpreter.getInputTensor(0).shape;
    return shape.length == 1 ? vector : [vector];
  }

  Object _zerosLikeTensor(List<int> shape) {
    final cleanShape = shape.map((d) => d <= 0 ? 1 : d).toList();
    final count = cleanShape.fold<int>(1, (a, b) => a * b);
    return List<double>.filled(count, 0.0).reshape(cleanShape);
  }

  List<double> _flattenTensor(Object? value) {
    final out = <double>[];
    void visit(Object? item) {
      if (item is num) {
        out.add(item.toDouble());
      } else if (item is List) {
        for (final child in item) {
          visit(child);
        }
      }
    }

    visit(value);
    return out;
  }

  List<List<List<double>>> _preprocessImage(Uint8List bytes) {
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw StateError('Could not decode image for TFLite preprocessing.');
    }
    final oriented = img.bakeOrientation(decoded);
    final resized = img.copyResize(oriented, width: 224, height: 224, interpolation: img.Interpolation.average);
    final gray = List<double>.filled(224 * 224, 0.0);
    for (var y = 0; y < 224; y++) {
      for (var x = 0; x < 224; x++) {
        final p = resized.getPixel(x, y);
        gray[y * 224 + x] = (0.299 * p.r + 0.587 * p.g + 0.114 * p.b).toDouble().clamp(0.0, 255.0).toDouble();
      }
    }

    final blurred = _gaussianBlur5x5(gray, 224, 224);
    final threshold = _otsuThreshold(blurred);
    var mask = blurred.map((v) => v > threshold ? 1.0 : 0.0).toList();
    final positives = mask.where((v) => v > 0.5).length;
    if ((mask.length - positives) < positives) {
      mask = mask.map((v) => v > 0.5 ? 0.0 : 1.0).toList();
    }

    mask = _morphClose(_morphOpen(mask, 224, 224, radius: 2), 224, 224, radius: 2);
    final depth = _distanceTransform(mask, 224, 224);
    final mask2d = List.generate(224, (y) => List.generate(224, (x) => mask[y * 224 + x]));
    final depth2d = List.generate(224, (y) => List.generate(224, (x) => depth[y * 224 + x] * mask[y * 224 + x]));
    return [mask2d, depth2d];
  }

  List<double> _gaussianBlur5x5(List<double> src, int width, int height) {
    const kernel = [1.0, 4.0, 6.0, 4.0, 1.0];
    final tmp = List<double>.filled(src.length, 0.0);
    final dst = List<double>.filled(src.length, 0.0);
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        var sum = 0.0;
        var weight = 0.0;
        for (var k = -2; k <= 2; k++) {
          final xx = (x + k).clamp(0, width - 1).toInt();
          final w = kernel[k + 2];
          sum += src[y * width + xx] * w;
          weight += w;
        }
        tmp[y * width + x] = sum / weight;
      }
    }
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        var sum = 0.0;
        var weight = 0.0;
        for (var k = -2; k <= 2; k++) {
          final yy = (y + k).clamp(0, height - 1).toInt();
          final w = kernel[k + 2];
          sum += tmp[yy * width + x] * w;
          weight += w;
        }
        dst[y * width + x] = sum / weight;
      }
    }
    return dst;
  }

  List<double> _erode(List<double> src, int width, int height, {required int radius}) {
    final dst = List<double>.filled(src.length, 0.0);
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        var keep = true;
        for (var yy = math.max(0, y - radius); yy <= math.min(height - 1, y + radius) && keep; yy++) {
          for (var xx = math.max(0, x - radius); xx <= math.min(width - 1, x + radius); xx++) {
            if (src[yy * width + xx] <= 0.5) {
              keep = false;
              break;
            }
          }
        }
        dst[y * width + x] = keep ? 1.0 : 0.0;
      }
    }
    return dst;
  }

  List<double> _dilate(List<double> src, int width, int height, {required int radius}) {
    final dst = List<double>.filled(src.length, 0.0);
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        var any = false;
        for (var yy = math.max(0, y - radius); yy <= math.min(height - 1, y + radius) && !any; yy++) {
          for (var xx = math.max(0, x - radius); xx <= math.min(width - 1, x + radius); xx++) {
            if (src[yy * width + xx] > 0.5) {
              any = true;
              break;
            }
          }
        }
        dst[y * width + x] = any ? 1.0 : 0.0;
      }
    }
    return dst;
  }

  List<double> _morphOpen(List<double> src, int width, int height, {required int radius}) =>
      _dilate(_erode(src, width, height, radius: radius), width, height, radius: radius);

  List<double> _morphClose(List<double> src, int width, int height, {required int radius}) =>
      _erode(_dilate(src, width, height, radius: radius), width, height, radius: radius);

  List<double> _distanceTransform(List<double> mask, int width, int height) {
    const inf = 1.0e9;
    const diag = 1.41421356237;
    final dist = List<double>.generate(mask.length, (i) => mask[i] > 0.5 ? inf : 0.0);

    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        final idx = y * width + x;
        if (dist[idx] == 0.0) continue;
        var best = dist[idx];
        if (x > 0) best = math.min(best, dist[idx - 1] + 1.0);
        if (y > 0) best = math.min(best, dist[idx - width] + 1.0);
        if (x > 0 && y > 0) best = math.min(best, dist[idx - width - 1] + diag);
        if (x < width - 1 && y > 0) best = math.min(best, dist[idx - width + 1] + diag);
        dist[idx] = best;
      }
    }

    var maxDist = 0.0;
    for (var y = height - 1; y >= 0; y--) {
      for (var x = width - 1; x >= 0; x--) {
        final idx = y * width + x;
        if (dist[idx] == 0.0) continue;
        var best = dist[idx];
        if (x < width - 1) best = math.min(best, dist[idx + 1] + 1.0);
        if (y < height - 1) best = math.min(best, dist[idx + width] + 1.0);
        if (x < width - 1 && y < height - 1) best = math.min(best, dist[idx + width + 1] + diag);
        if (x > 0 && y < height - 1) best = math.min(best, dist[idx + width - 1] + diag);
        dist[idx] = best;
        if (best.isFinite && best > maxDist && mask[idx] > 0.5) {
          maxDist = best;
        }
      }
    }

    if (maxDist <= 0.0) {
      return List<double>.filled(mask.length, 0.0);
    }
    return List<double>.generate(mask.length, (i) => mask[i] > 0.5 ? (dist[i] / maxDist).clamp(0.0, 1.0).toDouble() : 0.0);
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

  List<String> _targetNames(Map<String, dynamic> j) =>
      ((j['target_names'] ?? j['names']) as List).map((e) => e.toString()).toList();

  List<double> _numList(Map<String, dynamic> j, List<String> keys, int length, double fallback) {
    for (final key in keys) {
      final value = j[key];
      if (value is List) return value.map((e) => (e as num).toDouble()).toList();
    }
    return List<double>.filled(length, fallback);
  }

  Map<String, double> _inverseNormalize(List<double> predNorm, Map<String, dynamic> normalizerJson) {
    final names = _targetNames(normalizerJson);
    final means = _numList(normalizerJson, ['means', 'mean'], names.length, 0.0);
    final stds = _numList(normalizerJson, ['stds', 'std', 'scales', 'scale'], names.length, 1.0);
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
    final bmi = height.isFinite && weight.isFinite && height > 0 ? (weight / math.pow(height / 100.0, 2).toDouble()).clamp(10.0, 80.0).toDouble() : double.nan;
    final whr = waist.isFinite && hip.isFinite && hip > 0 ? (waist / hip).clamp(0.5, 2.0).toDouble() : double.nan;
    final whtr = waist.isFinite && height.isFinite && height > 0 ? (waist / height).clamp(0.2, 1.5).toDouble() : double.nan;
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
      'whr': whr,
      'whtr': whtr,
      'age': ageYears ?? double.nan,
      'age_years': ageYears ?? double.nan,
      'sex_code': sexCode,
    };
  }

  List<double> _transformStage2(Map<String, double> features, Map<String, dynamic> preprocessorJson) {
    final names = (preprocessorJson['feature_names'] as List).map((e) => e.toString()).toList();
    final medians = _numList(preprocessorJson, ['medians', 'median', 'fill_values'], names.length, 0.0);
    final means = _numList(preprocessorJson, ['means', 'mean'], names.length, 0.0);
    final stds = _numList(preprocessorJson, ['stds', 'std', 'scales', 'scale'], names.length, 1.0);
    final out = <double>[];
    for (var i = 0; i < names.length; i++) {
      final raw = features[names[i]];
      final filled = raw == null || !raw.isFinite ? medians[i] : raw;
      out.add((filled - means[i]) / stds[i]);
    }
    return out;
  }
}