import 'dart:convert';

import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';

import 'inference_result.dart';
import 'local_tflite_inference_stub.dart'
    if (dart.library.io) 'local_tflite_inference_io.dart';

class InferenceApi {
  final String endpoint;
  final bool preferLocalTflite;
  final bool requireLocalTflite;

  const InferenceApi({
    this.endpoint = const String.fromEnvironment(
      'BF_API_URL',
      defaultValue: 'http://localhost:8000/predict',
    ),
    this.preferLocalTflite = const bool.fromEnvironment(
      'BF_USE_TFLITE',
      defaultValue: true,
    ),
    this.requireLocalTflite = const bool.fromEnvironment(
      'BF_REQUIRE_TFLITE',
      defaultValue: false,
    ),
  });

  Future<InferenceResult> predict({
    required XFile frontImage,
    XFile? sideImage,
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
        if (requireLocalTflite) {
          throw StateError(
            'TFLite was required, but one or more model assets were not bundled. '
            'Run tools/copy_tflite_assets.py, then flutter clean and flutter pub get.',
          );
        }
      } catch (error) {
        if (requireLocalTflite) {
          throw StateError('TFLite inference was required but failed: $error');
        }
        // Note to people testing:
        // Non-mobile platforms and local TFLite failures fall back to the backend.
        // Use --dart-define=BF_REQUIRE_TFLITE=true during Android/iOS testing to
        // This makes local failures visible instead of silently using the backend.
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
    required XFile frontImage,
    XFile? sideImage,
    double? heightCm,
    double? weightKg,
    double? ageYears,
    String? sex,
  }) async {
    final frontBytes = await frontImage.readAsBytes();
    final sideBytes = sideImage == null ? null : await sideImage.readAsBytes();

    final payload = <String, dynamic>{
      'front_image_base64': base64Encode(frontBytes),
      'front_filename': frontImage.name,
      'side_image_base64': sideBytes == null ? null : base64Encode(sideBytes),
      'side_filename': sideImage?.name,
      'height_cm': heightCm,
      'weight_kg': weightKg,
      'age_years': ageYears,
      'sex': sex,
      'run_quality_checks': true,
      'prefer_tflite': false,
    };

    final response = await http.post(
      Uri.parse(endpoint),
      headers: const {'Content-Type': 'application/json; charset=utf-8'},
      body: jsonEncode(payload),
    );

    final decoded = response.body.isEmpty
        ? <String, dynamic>{}
        : Map<String, dynamic>.from(jsonDecode(response.body) as Map);

    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw Exception(decoded['error']?.toString() ?? 'Backend request failed with status ${response.statusCode}.');
    }
    if (decoded['ok'] == false) {
      throw Exception(decoded['error']?.toString() ?? 'Backend reported an unknown error.');
    }

    return InferenceResult.fromJson({
      ...decoded,
      'inference_source': decoded['inference_source'] ?? 'backend',
    });
  }
}