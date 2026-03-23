import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

class PhotoPage extends StatefulWidget {
  const PhotoPage({super.key});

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
    final XFile? image = await picker.pickImage(source: ImageSource.gallery);
    if (image != null) {
      setState(() {
        sideImage = File(image.path);
      });
    }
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
              child: const Text('Take / Pick Photo'),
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
      ),
      body: Center(
        child: SingleChildScrollView(
          child: Column(
            children: [
              imageBox('Front Body Picture', frontImage, pickFrontImage),
              const SizedBox(height: 20),
              imageBox('Side Body Picture', sideImage, pickSideImage),
              const SizedBox(height: 20),
            ],
          ),
        ),
      ),
    );
  }
}