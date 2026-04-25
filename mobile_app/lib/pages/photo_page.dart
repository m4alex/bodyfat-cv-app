import 'dart:async';
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'results_page.dart';
 
class PhotoPage extends StatefulWidget {
  final double? heightCm;
  final double? weightKg;
  final double? ageYears;
  final String? sex;

  const PhotoPage({
    super.key,
    required this.heightCm,
    required this.weightKg,
    required this.ageYears,
    required this.sex,
  });

  @override
  State<PhotoPage> createState() => _PhotoPageState();
}

class _PhotoPageState extends State<PhotoPage> {
  File? frontImage;
  File? sideImage;
  List<String> frontWarnings = const [];
  List<String> sideWarnings = const [];

  final ImagePicker picker = ImagePicker();

  Future<ui.Image> _decodeUiImage(Uint8List bytes) {
    final completer = Completer<ui.Image>();
    ui.decodeImageFromList(bytes, (image) {
      completer.complete(image);
    });
    return completer.future;
  }

  Future<List<String>> _runLocalChecks(File file, {required String label}) async {
    final warnings = <String>[];

    if (!await file.exists()) {
      warnings.add('$label image could not be read.');
      return warnings;
    }

    final bytes = await file.readAsBytes();
    if (bytes.isEmpty) {
      warnings.add('$label image could not be read.');
      return warnings;
    }

    try {
      final image = await _decodeUiImage(bytes);
      if (image.width >= image.height) {
        warnings.add('$label image should be portrait-oriented.');
      }
      if (image.height < 900 || image.width < 500) {
        warnings.add('$label image resolution is low.');
      }
    } catch (_) {
      warnings.add('$label image could not be decoded.');
    }

    return warnings;
  }

  Future<void> _pickFrontImage() async {
    final XFile? image = await picker.pickImage(source: ImageSource.camera);
    if (image == null) {
      return;
    }

    final file = File(image.path);
    final warnings = await _runLocalChecks(file, label: 'Front');

    setState(() {
      frontImage = file;
      frontWarnings = warnings;
    });
  }

  Future<void> _pickSideImage() async {
    final XFile? image = await picker.pickImage(source: ImageSource.camera);
    if (image == null) {
      return;
    }

    final file = File(image.path);
    final warnings = await _runLocalChecks(file, label: 'Side');

    setState(() {
      sideImage = file;
      sideWarnings = warnings;
    });
  }

  bool get _metadataIsPartialOrMissing {
    return widget.heightCm == null ||
        widget.weightKg == null ||
        widget.ageYears == null ||
        widget.sex == null;
  }

  void _submit() {
    if (frontImage == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Please take a front photo first.'),
          backgroundColor: Colors.red,
        ),
      );
      return;
    }

    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (context) => ResultsPage(
          heightCm: widget.heightCm,
          weightKg: widget.weightKg,
          ageYears: widget.ageYears,
          sex: widget.sex,
          frontImage: frontImage!,
          sideImage: sideImage,
        ),
      ),
    );
  }

  Widget _warningBox(List<String> warnings) {
    if (warnings.isEmpty) {
      return const SizedBox.shrink();
    }

    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(top: 8),
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: Colors.orange.shade50,
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: Colors.orange.shade200),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: warnings
            .map(
              (warning) => Padding(
                padding: const EdgeInsets.symmetric(vertical: 2),
                child: Text(
                  '• $warning',
                  style: TextStyle(color: Colors.orange.shade900),
                ),
              ),
            )
            .toList(),
      ),
    );
  }

  Widget _imageBox(String title, File? image, VoidCallback onTap, List<String> warnings) {
    return Card(
      child: SizedBox(
        width: 280,
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(
            children: [
              Text(
                title,
                style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 10),
              SizedBox(
                height: 220,
                child: image == null
                    ? const Icon(Icons.camera_alt, size: 80)
                    : Image.file(image, fit: BoxFit.cover),
              ),
              const SizedBox(height: 10),
              ElevatedButton(
                onPressed: onTap,
                child: Text(image == null ? 'Take Photo' : 'Retake Photo'),
              ),
              _warningBox(warnings),
            ],
          ),
        ),
      ),
    );
  }

  Widget _advisoryBanner(String text) {
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: Colors.amber.shade50,
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: Colors.amber.shade200),
      ),
      child: Text(
        text,
        style: TextStyle(color: Colors.amber.shade900),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Body Photos'),
        backgroundColor: Colors.tealAccent,
      ),
      body: Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(16),
          child: Column(
            children: [
              const Text(
                'Take a front and side photo.\nStand straight, keep your whole body visible, and use a plain background.',
                textAlign: TextAlign.center,
                style: TextStyle(fontSize: 14, color: Colors.grey),
              ),
              const SizedBox(height: 16),
              if (_metadataIsPartialOrMissing)
                _advisoryBanner(
                  'You did not provide all optional data, so the app must estimate more. Accuracy may be lower.',
                ),
              if (sideImage == null)
                _advisoryBanner(
                  'Your side photo is optional, but the estimate is usually better when you provide one.',
                ),
              _imageBox('Front Body Picture', frontImage, _pickFrontImage, frontWarnings),
              const SizedBox(height: 20),
              _imageBox('Side Body Picture (optional)', sideImage, _pickSideImage, sideWarnings),
              const SizedBox(height: 30),
              SizedBox(
                width: 280,
                child: ElevatedButton(
                  onPressed: _submit,
                  style: ElevatedButton.styleFrom(
                    backgroundColor: Colors.teal,
                    foregroundColor: Colors.white,
                    padding: const EdgeInsets.symmetric(vertical: 16),
                    textStyle: const TextStyle(fontSize: 18),
                  ),
                  child: const Text('Analyze Photos'),
                ),
              ),
              const SizedBox(height: 20),
              const Text(
                'Detailed blur, lighting, and contrast checks are also run by the backend before prediction.',
                style: TextStyle(fontSize: 12, color: Colors.grey),
                textAlign: TextAlign.center,
              ),
            ],
          ),
        ),
      ),
    );
  }
}