import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import '../services/inference_api.dart';
import '../services/inference_result.dart';
import 'theme/app_colors.dart';

class ResultsPage extends StatefulWidget {
  final double? heightCm;
  final double? weightKg;
  final double? ageYears;
  final String? sex;
  final XFile frontImage;
  final XFile? sideImage;

  const ResultsPage({
    super.key,
    required this.heightCm,
    required this.weightKg,
    required this.ageYears,
    required this.sex,
    required this.frontImage,
    required this.sideImage,
  });

  @override
  State<ResultsPage> createState() => _ResultsPageState();
}

class _ResultsPageState extends State<ResultsPage> {
  final InferenceApi _api = const InferenceApi();
  bool _isLoading = true;
  String? _errorMessage;
  InferenceResult? _result;

  @override
  void initState() {
    super.initState();
    _runInference();
  }

  Future<void> _runInference() async {
    setState(() {
      _isLoading = true;
      _errorMessage = null;
    });
    try {
      final result = await _api.predict(
        frontImage: widget.frontImage,
        sideImage: widget.sideImage,
        heightCm: widget.heightCm,
        weightKg: widget.weightKg,
        ageYears: widget.ageYears,
        sex: widget.sex,
      );
      if (!mounted) return;
      setState(() {
        _result = result;
        _isLoading = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _errorMessage = error.toString();
        _isLoading = false;
      });
    }
  }

  String _formatHeight(double? heightCm) {
    if (heightCm == null) return 'Not provided';
    final totalInches = heightCm / 2.54;
    final feet = totalInches ~/ 12;
    final inches = (totalInches - (feet * 12)).round();
    return '${heightCm.toStringAsFixed(1)} cm (${feet}\'${inches}")';
  }

  String _formatWeight(double? weightKg) {
    if (weightKg == null) return 'Not provided';
    final pounds = weightKg / 0.45359237;
    return '${weightKg.toStringAsFixed(1)} kg (${pounds.toStringAsFixed(0)} lbs)';
  }

  // Reusable card container
  Widget _card({required Widget child}) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        color: AppColors.cardBg,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: AppColors.cardBorder, width: 1),
      ),
      child: child,
    );
  }

  Widget _infoRow(String label, String value) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 6),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Expanded(
            child: Text(label,
                style: const TextStyle(color: AppColors.textMid, fontSize: 14)),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Text(value,
                textAlign: TextAlign.right,
                style: const TextStyle(
                    fontWeight: FontWeight.w600,
                    color: AppColors.textDark,
                    fontSize: 14)),
          ),
        ],
      ),
    );
  }

  Widget _divider() => const Divider(color: AppColors.cardBorder, height: 20);

  Widget _buildResultCard() {
    if (_isLoading) {
      return _card(
        child: const Column(
          children: [
            SizedBox(height: 8),
            CircularProgressIndicator(color: AppColors.primary),
            SizedBox(height: 16),
            Text('Running model inference...',
                style: TextStyle(fontSize: 15, color: AppColors.textMid)),
            SizedBox(height: 8),
          ],
        ),
      );
    }

    if (_errorMessage != null) {
      return Container(
        width: double.infinity,
        padding: const EdgeInsets.all(20),
        decoration: BoxDecoration(
          color: const Color(0xFFFFF0F0),
          borderRadius: BorderRadius.circular(16),
          border: Border.all(color: const Color(0xFFFFCDD2)),
        ),
        child: Column(
          children: [
            const Icon(Icons.error_outline_rounded,
                size: 56, color: Colors.redAccent),
            const SizedBox(height: 12),
            const Text('Inference failed',
                style: TextStyle(
                    fontSize: 20,
                    fontWeight: FontWeight.bold,
                    color: AppColors.textDark)),
            const SizedBox(height: 8),
            Text(_errorMessage!,
                textAlign: TextAlign.center,
                style: const TextStyle(color: AppColors.textMid)),
            const SizedBox(height: 16),
            ElevatedButton(
              onPressed: _runInference,
              style: ElevatedButton.styleFrom(
                backgroundColor: AppColors.primary,
                foregroundColor: Colors.white,
                shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12)),
              ),
              child: const Text('Retry'),
            ),
          ],
        ),
      );
    }

    final percent = _result?.bodyFatPercent;
    return _card(
      child: Column(
        children: [
          Container(
            width: 56,
            height: 56,
            decoration: BoxDecoration(
              color: AppColors.logoTile,
              borderRadius: BorderRadius.circular(16),
            ),
            child: const Icon(Icons.analytics_rounded,
                size: 30, color: AppColors.primary),
          ),
          const SizedBox(height: 14),
          const Text('Estimated Body Fat %',
              style: TextStyle(fontSize: 15, color: AppColors.textMid)),
          const SizedBox(height: 8),
          Text(
            percent == null ? '-- %' : '${percent.toStringAsFixed(1)} %',
            style: const TextStyle(
              fontSize: 60,
              fontWeight: FontWeight.bold,
              color: AppColors.primary,
              height: 1,
            ),
          ),
          const SizedBox(height: 10),
          Container(
            padding:
                const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
            decoration: BoxDecoration(
              color: AppColors.logoTile,
              borderRadius: BorderRadius.circular(20),
            ),
            child: Text(
              _result?.usedSideFallback == true
                  ? 'Side fallback used • ${_result?.inferenceSource ?? 'unknown'}'
                  : 'Inference completed • ${_result?.inferenceSource ?? 'unknown'}',
              style: const TextStyle(fontSize: 12, color: AppColors.primary),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildWarningsCard() {
    final warnings = _result?.warnings ?? const [];
    if (warnings.isEmpty) return const SizedBox.shrink();
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: AppColors.cardBg,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: AppColors.cardBorder),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: const [
              Icon(Icons.info_outline_rounded,
                  color: AppColors.primary, size: 18),
              SizedBox(width: 8),
              Text('Notes',
                  style: TextStyle(
                      fontWeight: FontWeight.w600,
                      color: AppColors.textDark,
                      fontSize: 14)),
            ],
          ),
          const SizedBox(height: 10),
          ...warnings.map((w) => Padding(
                padding: const EdgeInsets.symmetric(vertical: 3),
                child: Text('• $w',
                    style: const TextStyle(
                        color: AppColors.textMid, fontSize: 13)),
              )),
        ],
      ),
    );
  }

  Widget _buildInfoCard() {
    final sexText = widget.sex ?? 'Not provided';
    final ageText = widget.ageYears == null
        ? 'Not provided'
        : widget.ageYears!.toStringAsFixed(0);
    return _card(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text('Your Info',
              style: TextStyle(
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                  color: AppColors.textDark)),
          _divider(),
          _infoRow('Height', _formatHeight(widget.heightCm)),
          _infoRow('Weight', _formatWeight(widget.weightKg)),
          _infoRow('Age', ageText),
          _infoRow('Sex', sexText),
        ],
      ),
    );
  }

  Widget _buildMeasurementsCard() {
    final data = _result?.predictedMeasurements ?? const <String, double?>{};
    if (data.isEmpty) return const SizedBox.shrink();
    final orderedKeys = [
      'height', 'weight', 'chest', 'waist',
      'hip', 'neck', 'abdomen', 'thigh'
    ];
    return _card(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text('Predicted Measurements',
              style: TextStyle(
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                  color: AppColors.textDark)),
          _divider(),
          ...orderedKeys.where(data.containsKey).map((key) {
            final value = data[key];
            final label = key[0].toUpperCase() + key.substring(1);
            return _infoRow(
                label, value == null ? 'Unavailable' : '${value.toStringAsFixed(1)} cm');
          }),
        ],
      ),
    );
  }

  Widget _imagePreview(XFile image, {double height = 150}) {
    return FutureBuilder<Uint8List>(
      future: image.readAsBytes(),
      builder: (context, snapshot) {
        if (!snapshot.hasData) {
          return SizedBox(
              height: height,
              child: const Center(
                  child: CircularProgressIndicator(color: AppColors.primary)));
        }
        return ClipRRect(
          borderRadius: BorderRadius.circular(12),
          child: Image.memory(snapshot.data!,
              height: height, fit: BoxFit.cover, width: double.infinity),
        );
      },
    );
  }

  Widget _buildPhotosCard() {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Expanded(
          child: Column(
            children: [
              const Text('Front',
                  style: TextStyle(
                      fontWeight: FontWeight.w600,
                      color: AppColors.textDark)),
              const SizedBox(height: 8),
              _imagePreview(widget.frontImage),
            ],
          ),
        ),
        const SizedBox(width: 12),
        Expanded(
          child: Column(
            children: [
              const Text('Side',
                  style: TextStyle(
                      fontWeight: FontWeight.w600,
                      color: AppColors.textDark)),
              const SizedBox(height: 8),
              widget.sideImage == null
                  ? Container(
                      height: 150,
                      alignment: Alignment.center,
                      decoration: BoxDecoration(
                        color: AppColors.logoTile,
                        borderRadius: BorderRadius.circular(12),
                      ),
                      child: const Text('Not provided',
                          style: TextStyle(color: AppColors.textMid)),
                    )
                  : _imagePreview(widget.sideImage!),
            ],
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.white,
      appBar: AppBar(
        title: const Text(
          'Results',
          style: TextStyle(
              color: Colors.white, fontWeight: FontWeight.w600, fontSize: 18),
        ),
        backgroundColor: AppColors.primary,
        elevation: 0,
        iconTheme: const IconThemeData(color: Colors.white),
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(24.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            _buildResultCard(),
            const SizedBox(height: 16),
            _buildWarningsCard(),
            if ((_result?.warnings ?? const []).isNotEmpty)
              const SizedBox(height: 16),
            _buildInfoCard(),
            const SizedBox(height: 16),
            _buildMeasurementsCard(),
            if ((_result?.predictedMeasurements ?? {}).isNotEmpty)
              const SizedBox(height: 16),
            _buildPhotosCard(),
            const SizedBox(height: 28),
            SizedBox(
              width: double.infinity,
              child: ElevatedButton(
                onPressed: () =>
                    Navigator.popUntil(context, (route) => route.isFirst),
                style: ElevatedButton.styleFrom(
                  backgroundColor: AppColors.primary,
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(vertical: 18),
                  shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(30)),
                  textStyle: const TextStyle(
                      fontSize: 17,
                      fontWeight: FontWeight.w700,
                      letterSpacing: 0.2),
                  elevation: 0,
                ),
                child: const Text('Start Over'),
              ),
            ),
            const SizedBox(height: 16),
          ],
        ),
      ),
    );
  }
}