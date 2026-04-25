import 'dart:io';
import 'package:flutter/material.dart';
import '../services/inference_api.dart';

class ResultsPage extends StatefulWidget {
  final double? heightCm;
  final double? weightKg;
  final double? ageYears;
  final String? sex;
  final File frontImage;
  final File? sideImage;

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

      if (!mounted) {
        return;
      }

      setState(() {
        _result = result;
        _isLoading = false;
      });
    } catch (error) {
      if (!mounted) {
        return;
      }

      setState(() {
        _errorMessage = error.toString();
        _isLoading = false;
      });
    }
  }

  String _formatHeight(double? heightCm) {
    if (heightCm == null) {
      return 'Not provided';
    }
    final totalInches = heightCm / 2.54;
    final feet = totalInches ~/ 12;
    final inches = (totalInches - (feet * 12)).round();
    return '${heightCm.toStringAsFixed(1)} cm (${feet}\'${inches}")';
  }

  String _formatWeight(double? weightKg) {
    if (weightKg == null) {
      return 'Not provided';
    }
    final pounds = weightKg / 0.45359237;
    return '${weightKg.toStringAsFixed(1)} kg (${pounds.toStringAsFixed(0)} lbs)';
  }

  Widget _infoRow(String label, String value) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Expanded(child: Text(label, style: const TextStyle(color: Colors.grey))),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              value,
              textAlign: TextAlign.right,
              style: const TextStyle(fontWeight: FontWeight.bold),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildResultCard() {
    if (_isLoading) {
      return Card(
        color: Colors.teal.shade50,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
        child: const Padding(
          padding: EdgeInsets.all(24.0),
          child: Column(
            children: [
              SizedBox(height: 8),
              CircularProgressIndicator(),
              SizedBox(height: 16),
              Text(
                'Running model inference...',
                style: TextStyle(fontSize: 16, color: Colors.grey),
              ),
            ],
          ),
        ),
      );
    }

    if (_errorMessage != null) {
      return Card(
        color: Colors.red.shade50,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
        child: Padding(
          padding: const EdgeInsets.all(24.0),
          child: Column(
            children: [
              const Icon(Icons.error_outline, size: 56, color: Colors.red),
              const SizedBox(height: 12),
              const Text(
                'Inference failed',
                style: TextStyle(fontSize: 20, fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 8),
              Text(
                _errorMessage!,
                textAlign: TextAlign.center,
                style: const TextStyle(color: Colors.black87),
              ),
              const SizedBox(height: 16),
              ElevatedButton(
                onPressed: _runInference,
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.red,
                  foregroundColor: Colors.white,
                ),
                child: const Text('Retry'),
              ),
            ],
          ),
        ),
      );
    }

    final percent = _result?.bodyFatPercent;

    // BF% Result card
    return Card(
      color: Colors.teal.shade50,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
      child: Padding(
        padding: const EdgeInsets.all(24.0),
        child: Column(
          children: [
            const Icon(Icons.analytics, size: 60, color: Colors.teal),
            const SizedBox(height: 12),
            const Text(
              'Estimated Body Fat %',
              style: TextStyle(fontSize: 18, color: Colors.grey),
            ),
            const SizedBox(height: 8),
            Text(
              percent == null ? '-- %' : '${percent.toStringAsFixed(1)} %',
              style: const TextStyle(
                fontSize: 56,
                fontWeight: FontWeight.bold,
                color: Colors.teal,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              _result?.usedSideFallback == true
                  ? 'Side fallback used'
                  : 'Two-view inference completed',
              style: const TextStyle(fontSize: 13, color: Colors.grey),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildWarningsCard() {
    final warnings = _result?.warnings ?? const [];

    if (warnings.isEmpty) {
      return const SizedBox.shrink();
    }

    return Card(
      color: Colors.orange.shade50,
      child: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: warnings
              .map(
                (warning) => Padding(
                  padding: const EdgeInsets.symmetric(vertical: 4),
                  child: Text('• $warning'),
                ),
              )
              .toList(),
        ),
      ),
    );
  }

  Widget _buildMeasurementsCard() {
    final data = _result?.predictedMeasurements ?? const <String, double?>{};
    if (data.isEmpty) {
      return const SizedBox.shrink();
    }

    final orderedKeys = [
      'height',
      'weight',
      'chest',
      'waist',
      'hip',
      'neck',
      'abdomen',
      'thigh',
    ];

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              'Predicted Measurements',
              style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
            ),
            const Divider(),
            ...orderedKeys.where(data.containsKey).map(
              (key) {
                final value = data[key];
                final label = key[0].toUpperCase() + key.substring(1);
                return _infoRow(
                  label,
                  value == null ? 'Unavailable' : '${value.toStringAsFixed(1)} cm',
                );
              },
            ),
          ],
        ),
      ),
    );
  }

  // Photo previews
  Widget _buildPhotosCard() {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Expanded(
          child: Column(
            children: [
              const Text('Front', style: TextStyle(fontWeight: FontWeight.bold)),
              const SizedBox(height: 8),
              ClipRRect(
                borderRadius: BorderRadius.circular(8),
                child: Image.file(widget.frontImage, height: 150, fit: BoxFit.cover),
              ),
            ],
          ),
        ),
        const SizedBox(width: 16),
        Expanded(
          child: Column(
            children: [
              const Text('Side', style: TextStyle(fontWeight: FontWeight.bold)),
              const SizedBox(height: 8),
              widget.sideImage == null
                  ? Container(
                      height: 150,
                      alignment: Alignment.center,
                      decoration: BoxDecoration(
                        color: Colors.grey.shade200,
                        borderRadius: BorderRadius.circular(8),
                      ),
                      child: const Text('Not provided'),
                    )
                  : ClipRRect(
                      borderRadius: BorderRadius.circular(8),
                      child: Image.file(widget.sideImage!, height: 150, fit: BoxFit.cover),
                    ),
            ],
          ),
        ),
      ],
    );
  }

  // User info summary
  @override
  Widget build(BuildContext context) {
    final sexText = widget.sex ?? 'Not provided';
    final ageText = widget.ageYears == null
        ? 'Not provided'
        : widget.ageYears!.toStringAsFixed(0);

    return Scaffold(
      appBar: AppBar(
        title: const Text('Results'),
        backgroundColor: Colors.tealAccent,
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(24.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            const SizedBox(height: 20),
            _buildResultCard(),
            const SizedBox(height: 24),
            _buildWarningsCard(),
            if ((_result?.warnings ?? const []).isNotEmpty) const SizedBox(height: 24),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16.0),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Your Info',
                      style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                    ),
                    const Divider(),
                    _infoRow('Height', _formatHeight(widget.heightCm)),
                    _infoRow('Weight', _formatWeight(widget.weightKg)),
                    _infoRow('Age', ageText),
                    _infoRow('Sex', sexText),
                  ],
                ),
              ),
            ),
			
			// Try again button
            const SizedBox(height: 24),
            _buildMeasurementsCard(),
            const SizedBox(height: 24),
            _buildPhotosCard(),
            const SizedBox(height: 32),
            ElevatedButton(
              onPressed: () {
                Navigator.popUntil(context, (route) => route.isFirst);
              },
              style: ElevatedButton.styleFrom(
                backgroundColor: Colors.teal,
                foregroundColor: Colors.white,
                padding: const EdgeInsets.symmetric(vertical: 16),
                textStyle: const TextStyle(fontSize: 16),
              ),
              child: const Text('Start Over'),
            ),
          ],
        ),
      ),
    );
  }
}