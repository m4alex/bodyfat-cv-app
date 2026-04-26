import 'package:image_picker/image_picker.dart';

import 'inference_result.dart';

class LocalTfliteInference {
  Future<bool> isAvailable() async => false;

  Future<InferenceResult> predict({
    required XFile frontImage,
    XFile? sideImage,
    double? heightCm,
    double? weightKg,
    double? ageYears,
    String? sex,
  }) async {
    throw UnsupportedError('TFLite is not supported on this platform. Use backend fallback.');
  }
}