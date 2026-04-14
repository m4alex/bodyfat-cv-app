import 'dart:io';
import 'package:flutter/material.dart';
 
class ResultsPage extends StatelessWidget {
  final double height;
  final double weight;
  final String sex;
  final File frontImage;
  final File sideImage;
 
  const ResultsPage({
    super.key,
    required this.height,
    required this.weight,
    required this.sex,
    required this.frontImage,
    required this.sideImage,
  });
 
  @override
  Widget build(BuildContext context) {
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
 
            // Placeholder result card
            Card(
              color: Colors.teal.shade50,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(16),
              ),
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
                    const Text(
                      '-- %',
                      style: TextStyle(
                        fontSize: 64,
                        fontWeight: FontWeight.bold,
                        color: Colors.teal,
                      ),
                    ),
                    const SizedBox(height: 8),
                    const Text(
                      'AI model not connected yet',
                      style: TextStyle(fontSize: 13, color: Colors.grey),
                    ),
                  ],
                ),
              ),
            ),
 
            const SizedBox(height: 24),
 
            // User info summary
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16.0),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Your Info',
                      style: TextStyle(
                        fontSize: 16,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const Divider(),
                    _infoRow('Height', '${height ~/ 12}\'${(height % 12).toStringAsFixed(0)}"'),
                    _infoRow('Weight', '${weight.toStringAsFixed(0)} lbs'),
                    _infoRow('Sex', sex),
                  ],
                ),
              ),
            ),
 
            const SizedBox(height: 24),
 
            // Photo previews
            Row(
              children: [
                Expanded(
                  child: Column(
                    children: [
                      const Text('Front',
                          style: TextStyle(fontWeight: FontWeight.bold)),
                      const SizedBox(height: 8),
                      ClipRRect(
                        borderRadius: BorderRadius.circular(8),
                        child: Image.file(frontImage, height: 150, fit: BoxFit.cover),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 16),
                Expanded(
                  child: Column(
                    children: [
                      const Text('Side',
                          style: TextStyle(fontWeight: FontWeight.bold)),
                      const SizedBox(height: 8),
                      ClipRRect(
                        borderRadius: BorderRadius.circular(8),
                        child: Image.file(sideImage, height: 150, fit: BoxFit.cover),
                      ),
                    ],
                  ),
                ),
              ],
            ),
 
            const SizedBox(height: 32),
 
            // Try again button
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
 
  Widget _infoRow(String label, String value) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label, style: const TextStyle(color: Colors.grey)),
          Text(value, style: const TextStyle(fontWeight: FontWeight.bold)),
        ],
      ),
    );
  }
}