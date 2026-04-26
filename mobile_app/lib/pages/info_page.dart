import 'package:flutter/material.dart';
import 'photo_page.dart';

class InfoPage extends StatefulWidget {
  const InfoPage({super.key});

  @override
  State<InfoPage> createState() => _InfoPageState();
}

class _InfoPageState extends State<InfoPage> {
  final _formKey = GlobalKey<FormState>();
  final TextEditingController _heightFtController = TextEditingController();
  final TextEditingController _heightInController = TextEditingController();
  final TextEditingController _weightController = TextEditingController();
  final TextEditingController _ageController = TextEditingController();

  String? _selectedSex;

  final List<String> _sexOptions = ['Male', 'Female'];

  @override
  void dispose() {
    _heightFtController.dispose();
    _heightInController.dispose();
    _weightController.dispose();
    _ageController.dispose();
    super.dispose();
  }

  double? _parseHeightCm() {
    final ftText = _heightFtController.text.trim();
    final inText = _heightInController.text.trim();

    if (ftText.isEmpty && inText.isEmpty) {
      return null;
    }

    final ft = double.tryParse(ftText);
    final inches = double.tryParse(inText.isEmpty ? '0' : inText);

    if (ft == null || inches == null) {
      return null;
    }

    final totalInches = (ft * 12.0) + inches;
    return totalInches * 2.54;
  }

  double? _parseWeightKg() {
    final text = _weightController.text.trim();
    if (text.isEmpty) {
      return null;
    }
    final pounds = double.tryParse(text);
    if (pounds == null) {
      return null;
    }
    return pounds * 0.45359237;
  }

  double? _parseAgeYears() {
    final text = _ageController.text.trim();
    if (text.isEmpty) {
      return null;
    }
    return double.tryParse(text);
  }

  void _continue() {
    if (!_formKey.currentState!.validate()) {
      return;
    }

    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (context) => PhotoPage(
          heightCm: _parseHeightCm(),
          weightKg: _parseWeightKg(),
          ageYears: _parseAgeYears(),
          sex: _selectedSex,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Your Info'),
        backgroundColor: Colors.tealAccent,
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(24.0),
        child: Form(
          key: _formKey,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              const SizedBox(height: 20),
              const Text(
                'Optional details',
                style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold),
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 8),
              const Text(
                'You can skip any field. More details can improve accuracy, but they are not required.',
                style: TextStyle(fontSize: 14, color: Colors.grey),
                textAlign: TextAlign.center,
              ),
			  
			  // Height fields (feet + inches)
              const SizedBox(height: 32),
              const Text(
                'Height',
                style: TextStyle(fontSize: 14, color: Colors.grey),
              ),
              const SizedBox(height: 8),
              Row(
                children: [
                  Expanded(
                    child: TextFormField(
                      controller: _heightFtController,
                      keyboardType: TextInputType.number,
                      decoration: const InputDecoration(
                        labelText: 'Feet',
                        hintText: 'e.g. 5',
                        border: OutlineInputBorder(),
                        prefixIcon: Icon(Icons.height),
                        suffixText: 'ft',
                      ),
                      validator: (value) {
                        final text = value?.trim() ?? '';
                        if (text.isEmpty) {
                          if (_heightInController.text.trim().isNotEmpty) {
                            return 'Feet required';
                          }
                          return null;
                        }
                        final h = double.tryParse(text);
                        if (h == null || h < 1 || h > 8) {
                          return 'Invalid';
                        }
                        return null;
                      },
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: TextFormField(
                      controller: _heightInController,
                      keyboardType: TextInputType.number,
                      decoration: const InputDecoration(
                        labelText: 'Inches',
                        hintText: 'e.g. 10',
                        border: OutlineInputBorder(),
                        suffixText: 'in',
                      ),
                      validator: (value) {
                        final text = value?.trim() ?? '';
                        if (text.isEmpty) {
                          return null;
                        }
                        final i = double.tryParse(text);
                        if (i == null || i < 0 || i > 11) {
                          return 'Invalid';
                        }
                        if (_heightFtController.text.trim().isEmpty) {
                          return 'Feet required';
                        }
                        return null;
                      },
                    ),
                  ),
                ],
              ),
			  
			  // Weight field (lbs)
              const SizedBox(height: 20),
              TextFormField(
                controller: _weightController,
                keyboardType: TextInputType.number,
                decoration: const InputDecoration(
                  labelText: 'Weight (lbs)',
                  hintText: 'e.g. 160',
                  border: OutlineInputBorder(),
                  prefixIcon: Icon(Icons.monitor_weight),
                  suffixText: 'lbs',
                ),
                validator: (value) {
                  final text = value?.trim() ?? '';
                  if (text.isEmpty) {
                    return null;
                  }
                  final w = double.tryParse(text);
                  if (w == null || w < 50 || w > 1000) {
                    return 'Invalid';
                  }
                  return null;
                },
              ),
			  
			  // Age Field
              const SizedBox(height: 20),
              TextFormField(
                controller: _ageController,
                keyboardType: TextInputType.number,
                decoration: const InputDecoration(
                  labelText: 'Age (optional)',
                  hintText: 'e.g. 21',
                  border: OutlineInputBorder(),
                  prefixIcon: Icon(Icons.cake_outlined),
                ),
                validator: (value) {
                  final text = value?.trim() ?? '';
                  if (text.isEmpty) {
                    return null;
                  }
                  final age = double.tryParse(text);
                  if (age == null || age < 1 || age > 120) {
                    return 'Invalid';
                  }
                  return null;
                },
              ),
			  
			  // Sex dropdown
              const SizedBox(height: 20),
              DropdownButtonFormField<String>(
                value: _selectedSex,
                decoration: const InputDecoration(
                  labelText: 'Sex (optional)',
                  border: OutlineInputBorder(),
                  prefixIcon: Icon(Icons.person),
                ),
                items: _sexOptions.map((sex) {
                  return DropdownMenuItem(value: sex, child: Text(sex));
                }).toList(),
                onChanged: (value) {
                  setState(() {
                    _selectedSex = value;
                  });
                },
              ),
			  
			  // Continue button
              const SizedBox(height: 40),
              ElevatedButton(
                onPressed: _continue,
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.teal,
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(vertical: 16),
                  textStyle: const TextStyle(fontSize: 18),
                ),
                child: const Text('Continue to Photos'),
              ),
            ],
          ),
        ),
      ),
    );
  }
}