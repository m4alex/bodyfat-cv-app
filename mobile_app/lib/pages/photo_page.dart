import 'dart:typed_data';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'results_page.dart';
import 'theme/app_colors.dart';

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
  XFile? frontImage;
  XFile? sideImage;
  List<String> frontWarnings = const [];
  List<String> sideWarnings = const [];

  final ImagePicker picker = ImagePicker();

  Future<ui.Image> _decodeUiImage(Uint8List bytes) async {
    final codec = await ui.instantiateImageCodec(bytes);
    final frame = await codec.getNextFrame();
    return frame.image;
  }

  Future<List<String>> _runLocalChecks(XFile file, {required String label}) async {
    final warnings = <String>[];
    final bytes = await file.readAsBytes();
    if (bytes.isEmpty) {
      warnings.add('$label image could not be read.');
      return warnings;
    }
    try {
      final image = await _decodeUiImage(bytes);
      if (image.width >= image.height) warnings.add('$label image should be portrait-oriented.');
      if (image.height < 900 || image.width < 500) warnings.add('$label image resolution is low.');
    } catch (_) {
      warnings.add('$label image could not be decoded.');
    }
    return warnings;
  }

  Future<void> _pickFrontImage(ImageSource source) async {
    final XFile? image = await picker.pickImage(source: source);
    if (image == null) return;
    final warnings = await _runLocalChecks(image, label: 'Front');
    setState(() {
      frontImage = image;
      frontWarnings = warnings;
    });
  }

  Future<void> _pickSideImage(ImageSource source) async {
    final XFile? image = await picker.pickImage(source: source);
    if (image == null) return;
    final warnings = await _runLocalChecks(image, label: 'Side');
    setState(() {
      sideImage = image;
      sideWarnings = warnings;
    });
  }

  bool get _metadataIsPartialOrMissing =>
      widget.heightCm == null ||
      widget.weightKg == null ||
      widget.ageYears == null ||
      widget.sex == null;

  void _submit() {
    if (frontImage == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: const Text('Please take a front photo first.'),
          backgroundColor: AppColors.primaryDark,
          behavior: SnackBarBehavior.floating,
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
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

  Widget _imagePreview(XFile? image) {
    if (image == null) {
      return Container(
        height: 220,
        decoration: BoxDecoration(
          color: AppColors.logoTile,
          borderRadius: BorderRadius.circular(12),
        ),
        child: const Center(
          child: Icon(Icons.camera_alt_rounded, size: 64, color: AppColors.primary),
        ),
      );
    }
    return FutureBuilder<Uint8List>(
      future: image.readAsBytes(),
      builder: (context, snapshot) {
        if (!snapshot.hasData) {
          return const SizedBox(
            height: 220,
            child: Center(child: CircularProgressIndicator(color: AppColors.primary)),
          );
        }
        return ClipRRect(
          borderRadius: BorderRadius.circular(12),
          child: SizedBox(
            height: 220,
            child: Image.memory(snapshot.data!, fit: BoxFit.cover, width: double.infinity),
          ),
        );
      },
    );
  }

  Widget _warningBox(List<String> warnings) {
    if (warnings.isEmpty) return const SizedBox.shrink();
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(top: 10),
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: AppColors.logoTile,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: AppColors.cardBorder),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: warnings
            .map((w) => Text('• $w',
                style: const TextStyle(color: AppColors.primaryDark, fontSize: 13)))
            .toList(),
      ),
    );
  }

  Widget _advisoryBanner(String text) {
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: AppColors.cardBg,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: AppColors.cardBorder),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Icon(Icons.info_outline_rounded, color: AppColors.primary, size: 18),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              text,
              style: const TextStyle(color: AppColors.textMid, fontSize: 13),
            ),
          ),
        ],
      ),
    );
  }

  Widget _imageBox(
    String title,
    XFile? image,
    VoidCallback onCameraTap,
    VoidCallback onGalleryTap,
    List<String> warnings,
  ) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: AppColors.cardBg,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: AppColors.cardBorder, width: 1),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            title,
            style: const TextStyle(
              fontSize: 16,
              fontWeight: FontWeight.w600,
              color: AppColors.textDark,
            ),
          ),
          const SizedBox(height: 12),
          _imagePreview(image),
          _warningBox(warnings),
          const SizedBox(height: 12),
          Row(
            children: [
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: onCameraTap,
                  icon: const Icon(Icons.camera_alt_rounded, size: 18),
                  label: const Text('Take'),
                  style: OutlinedButton.styleFrom(
                    foregroundColor: AppColors.primary,
                    side: const BorderSide(color: AppColors.primary),
                    padding: const EdgeInsets.symmetric(vertical: 12),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12),
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: onGalleryTap,
                  icon: const Icon(Icons.photo_library_rounded, size: 18),
                  label: const Text('Choose'),
                  style: OutlinedButton.styleFrom(
                    foregroundColor: AppColors.primary,
                    side: const BorderSide(color: AppColors.primary),
                    padding: const EdgeInsets.symmetric(vertical: 12),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.white,
      appBar: AppBar(
        title: const Text(
          'Body Photos',
          style: TextStyle(
            color: Colors.white,
            fontWeight: FontWeight.w600,
            fontSize: 18,
          ),
        ),
        backgroundColor: AppColors.primary,
        elevation: 0,
        iconTheme: const IconThemeData(color: Colors.white),
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(24),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Instructions
            const Text(
              'Take a front and side photo.',
              textAlign: TextAlign.center,
              style: TextStyle(
                fontSize: 16,
                fontWeight: FontWeight.w600,
                color: AppColors.textDark,
              ),
            ),
            const SizedBox(height: 4),
            const Text(
              'Stand straight, keep your whole body visible,\nand use a plain background.',
              textAlign: TextAlign.center,
              style: TextStyle(fontSize: 13, color: AppColors.textMid),
            ),

            const SizedBox(height: 20),

            // Advisory banners
            if (_metadataIsPartialOrMissing)
              _advisoryBanner(
                'You did not provide all optional data, so the app must estimate more. Accuracy may be lower.',
              ),
            if (sideImage == null)
              _advisoryBanner(
                'Your side photo is optional, but the estimate is usually better when you provide one.',
              ),

            // Front photo
            _imageBox(
              'Front Body Picture',
              frontImage,
              () => _pickFrontImage(ImageSource.camera),
              () => _pickFrontImage(ImageSource.gallery),
              frontWarnings,
            ),

            const SizedBox(height: 16),

            // Side photo
            _imageBox(
              'Side Body Picture (optional)',
              sideImage,
              () => _pickSideImage(ImageSource.camera),
              () => _pickSideImage(ImageSource.gallery),
              sideWarnings,
            ),

            const SizedBox(height: 28),

            // Analyze button
            SizedBox(
              width: double.infinity,
              child: ElevatedButton(
                onPressed: _submit,
                style: ElevatedButton.styleFrom(
                  backgroundColor: AppColors.primary,
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(vertical: 18),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(30),
                  ),
                  textStyle: const TextStyle(
                    fontSize: 17,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 0.2,
                  ),
                  elevation: 0,
                ),
                child: const Text('Analyze Photos'),
              ),
            ),

            const SizedBox(height: 12),

            const Text(
              'Detailed blur, lighting, and contrast checks are run\nby the backend before prediction.',
              style: TextStyle(fontSize: 12, color: AppColors.textLight),
              textAlign: TextAlign.center,
            ),

            const SizedBox(height: 16),
          ],
        ),
      ),
    );
  }
}