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