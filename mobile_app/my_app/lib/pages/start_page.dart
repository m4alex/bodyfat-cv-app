import 'package:flutter/material.dart';
import 'photo_page.dart';

class StartPage extends StatelessWidget {
  const StartPage({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.tealAccent,
      body: Center(
        child: ElevatedButton(
          onPressed: () {
            Navigator.push(
              context,
              MaterialPageRoute(builder: (context) => const PhotoPage()),
            );
          },
          child: const Text('Click to Continue'),
        ),
      ),
    );
  }
}