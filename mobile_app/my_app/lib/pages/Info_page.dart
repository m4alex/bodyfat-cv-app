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
  String? _selectedSex;
 
  final List<String> _sexOptions = ['Male', 'Female'];
 
  @override
  void dispose() {
    _heightFtController.dispose();
    _heightInController.dispose();
    _weightController.dispose();
    super.dispose();
  }
 
  void _continue() {
    if (_formKey.currentState!.validate()) {
      final double ft = double.parse(_heightFtController.text);
      final double inches = double.parse(
          _heightInController.text.isEmpty ? '0' : _heightInController.text);
      final double totalInches = (ft * 12) + inches;
 
      Navigator.push(
        context,
        MaterialPageRoute(
          builder: (context) => PhotoPage(
            height: totalInches,
            weight: double.parse(_weightController.text),
            sex: _selectedSex!,
          ),
        ),
      );
    }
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
                'Enter your details',
                style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold),
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 8),
              const Text(
                'This helps the AI model give a more accurate estimate.',
                style: TextStyle(fontSize: 14, color: Colors.grey),
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 32),
 
              // Height fields (feet + inches)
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
                        if (value == null || value.isEmpty) {
                          return 'Required';
                        }
                        final h = double.tryParse(value);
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
                        if (value == null || value.isEmpty) return null;
                        final i = double.tryParse(value);
                        if (i == null || i < 0 || i > 11) {
                          return 'Invalid (0-11)';
                        }
                        return null;
                      },
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 20),
 
              // Weight field (lbs)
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
                  if (value == null || value.isEmpty) {
                    return 'Please enter your weight';
                  }
                  final w = double.tryParse(value);
                  if (w == null || w < 50 || w > 1000) {
                    return 'Please enter a valid weight in lbs';
                  }
                  return null;
                },
              ),
              const SizedBox(height: 20),
 
              // Sex dropdown
              DropdownButtonFormField<String>(
                value: _selectedSex,
                decoration: const InputDecoration(
                  labelText: 'Sex',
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
                validator: (value) {
                  if (value == null) {
                    return 'Please select your sex';
                  }
                  return null;
                },
              ),
              const SizedBox(height: 40),
 
              // Continue button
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