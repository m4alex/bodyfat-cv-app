import 'dart:convert';
import 'dart:io';

import 'local_tflite_inference.dart';

class InferenceResult {
  final double? bodyFatPercent;
  final Map<String, double?> predictedMeasurements;
  final Map<String, double?> stage2Features;
  final Map<String, dynamic>? qualityReport;
  final List<String> warnings;
  final bool usedSideFallback;
  final String? errorMessage;
  final String inferenceSource;

  const InferenceResult({
    required this.bodyFatPercent,
    required this.predictedMeasurements,
    required this.stage2Features,
    required this.qualityReport,
    required this.warnings,
    required this.usedSideFallback,
    required this.errorMessage,
    this.inferenceSource = 'backend',
  });

  bool get ok => errorMessage == null && bodyFatPercent != null;

  factory InferenceResult.fromJson(Map<String, dynamic> json) {
    double? parseDouble(dynamic value) {
      if (value == null) return null;
      if (value is num) return value.toDouble();
      return double.tryParse(value.toString());
    }

    Map<String, double?> parseMap(dynamic value) {
      if (value is! Map) return <String, double?>{};
      return value.map((key, raw) => MapEntry(key.toString(), parseDouble(raw)));
    }

    return InferenceResult(
      bodyFatPercent: parseDouble(json['body_fat_percent']),
      predictedMeasurements: parseMap(json['predicted_measurements']),
      stage2Features: parseMap(json['stage2_features']),
      qualityReport: json['quality_report'] is Map<String, dynamic>
          ? json['quality_report'] as Map<String, dynamic>
          : (json['quality_report'] is Map
              ? Map<String, dynamic>.from(json['quality_report'] as Map)
              : null),
      warnings: (json['warnings'] as List<dynamic>? ?? const [])
          .map((e) => e.toString())
          .toList(),
      usedSideFallback: json['used_side_fallback'] == true,
      errorMessage: json['error']?.toString(),
      inferenceSource: json['inference_source']?.toString() ?? 'backend',
    );
  }
}

class InferenceApi {
  final String endpoint;
  final bool preferLocalTflite;

  const InferenceApi({
    this.endpoint = const String.fromEnvironment(
      'BF_API_URL',
      defaultValue: 'http://10.0.2.2:8000/predict',
    ),
    this.preferLocalTflite = true,
  });

  Future<InferenceResult> predict({
    required File frontImage,
    File? sideImage,
    double? heightCm,
    double? weightKg,
    double? ageYears,
    String? sex,
  }) async {
    if (preferLocalTflite) {
      try {
        final local = LocalTfliteInference();
        if (await local.isAvailable()) {
          return await local.predict(
            frontImage: frontImage,
            sideImage: sideImage,
            heightCm: heightCm,
            weightKg: weightKg,
            ageYears: ageYears,
            sex: sex,
          );
        }
      } catch (_) {
        // Fall through to backend. The backend path is the safety net when
        // TFLite assets are missing, stale, or fail on a device.
      }
    }

    return _predictWithBackend(
      frontImage: frontImage,
      sideImage: sideImage,
      heightCm: heightCm,
      weightKg: weightKg,
      ageYears: ageYears,
      sex: sex,
    );
  }

  Future<InferenceResult> _predictWithBackend({
    required File frontImage,
    File? sideImage,
    double? heightCm,
    double? weightKg,
    double? ageYears,
    String? sex,
  }) async {
    final uri = Uri.parse(endpoint);
    final client = HttpClient();

    try {
      final request = await client.postUrl(uri);
      request.headers.contentType = ContentType.json;

      final payload = <String, dynamic>{
        'front_image_base64': base64Encode(await frontImage.readAsBytes()),
        'front_filename': frontImage.path.split(Platform.pathSeparator).last,
        'side_image_base64': sideImage == null ? null : base64Encode(await sideImage.readAsBytes()),
        'side_filename': sideImage?.path.split(Platform.pathSeparator).last,
        'height_cm': heightCm,
        'weight_kg': weightKg,
        'age_years': ageYears,
        'sex': sex,
        'run_quality_checks': true,
        'prefer_tflite': false,
      };

      request.write(jsonEncode(payload));
      final response = await request.close();
      final responseBody = await utf8.decoder.bind(response).join();

      final decoded = responseBody.isEmpty
          ? <String, dynamic>{}
          : Map<String, dynamic>.from(jsonDecode(responseBody) as Map);

      if (response.statusCode < 200 || response.statusCode >= 300) {
        final error = decoded['error']?.toString() ?? 'Request failed with status ${response.statusCode}.';
        throw Exception(error);
      }

      if (decoded['ok'] == false) {
        throw Exception(decoded['error']?.toString() ?? 'Backend reported an unknown error.');
      }

      return InferenceResult.fromJson({...decoded, 'inference_source': decoded['inference_source'] ?? 'backend'});
    } on SocketException {
      throw Exception(
        'Could not reach the inference server at $endpoint. Start frontend_api_server.py and make sure the phone/emulator can reach that address.',
      );
    } finally {
      client.close(force: true);
    }
  }
}