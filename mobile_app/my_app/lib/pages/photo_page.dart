import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'results_page.dart';
 
class PhotoPage extends StatefulWidget {
  final double height;
  final double weight;
  final String sex;
 
  const PhotoPage({
    super.key,
    required this.height,
    required this.weight,
    required this.sex,
  });
 
  @override
  State<PhotoPage> createState() => _PhotoPageState();
}
 
class _PhotoPageState extends State<PhotoPage> {
  File? frontImage;
  File? sideImage;
 
  final ImagePicker picker = ImagePicker();
 
  Future<void> pickFrontImage() async {
    final XFile? image = await picker.pickImage(source: ImageSource.camera);
    if (image != null) {
      setState(() {
        frontImage = File(image.path);
      });
    }
  }
 
  Future<void> pickSideImage() async {
    final XFile? image = await picker.pickImage(source: ImageSource.camera);
    if (image != null) {
      setState(() {
        sideImage = File(image.path);
      });
    }
  }
 
  void _submit() {
    if (frontImage == null || sideImage == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Please take both a front and side photo first.'),
          backgroundColor: Colors.red,
        ),
      );
      return;
    }
 
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (context) => ResultsPage(
          height: widget.height,
          weight: widget.weight,
          sex: widget.sex,
          frontImage: frontImage!,
          sideImage: sideImage!,
        ),
      ),
    );
  }
 
  Widget imageBox(String title, File? image, VoidCallback onTap) {
    return Card(
      child: SizedBox(
        width: 250,
        height: 250,
        child: Column(
          children: [
            const SizedBox(height: 10),
            Text(
              title,
              style: const TextStyle(
                fontSize: 18,
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: 10),
            Expanded(
              child: image == null
                  ? const Icon(Icons.camera_alt, size: 80)
                  : Image.file(image),
            ),
            const SizedBox(height: 10),
            ElevatedButton(
              onPressed: onTap,
              child: const Text('Take Photo'),
            ),
            const SizedBox(height: 10),
          ],
        ),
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
                'Take a front and side photo\nStand straight against a plain background',
                textAlign: TextAlign.center,
                style: TextStyle(fontSize: 14, color: Colors.grey),
              ),
              const SizedBox(height: 16),
              imageBox('Front Body Picture', frontImage, pickFrontImage),
              const SizedBox(height: 20),
              imageBox('Side Body Picture', sideImage, pickSideImage),
              const SizedBox(height: 30),
              SizedBox(
                width: 250,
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
            ],
          ),
        ),
      ),
    );
  }
}