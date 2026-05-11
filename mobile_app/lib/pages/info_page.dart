import 'package:flutter/material.dart';
import 'photo_page.dart';
import 'theme/app_colors.dart';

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
    if (ftText.isEmpty && inText.isEmpty) return null;
    final ft = double.tryParse(ftText);
    final inches = double.tryParse(inText.isEmpty ? '0' : inText);
    if (ft == null || inches == null) return null;
    return ((ft * 12.0) + inches) * 2.54;
  }

  double? _parseWeightKg() {
    final text = _weightController.text.trim();
    if (text.isEmpty) return null;
    final pounds = double.tryParse(text);
    return pounds == null ? null : pounds * 0.45359237;
  }

  double? _parseAgeYears() {
    final text = _ageController.text.trim();
    if (text.isEmpty) return null;
    return double.tryParse(text);
  }

  void _continue() {
    if (!_formKey.currentState!.validate()) return;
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

  InputDecoration _fieldDecoration({
    required String label,
    required String hint,
    required IconData icon,
    String? suffix,
  }) {
    return InputDecoration(
      floatingLabelBehavior: FloatingLabelBehavior.never,
      labelText: label,
      hintText: hint,
      suffixText: suffix,
      labelStyle: const TextStyle(color: AppColors.textMid),
      hintStyle: const TextStyle(color: AppColors.textLight),
      prefixIcon: Icon(icon, color: AppColors.primary, size: 20),
      filled: true,
      fillColor: AppColors.cardBg,
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: AppColors.cardBorder, width: 1),
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: AppColors.primary, width: 1.5),
      ),
      errorBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: Colors.redAccent, width: 1),
      ),
      focusedErrorBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: Colors.redAccent, width: 1.5),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.white,
      appBar: AppBar(
        title: const Text(
          'Your Info',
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
        padding: const EdgeInsets.symmetric(horizontal: 24.0, vertical: 28.0),
        child: Form(
          key: _formKey,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Header
              const Text(
                'Optional details',
                style: TextStyle(
                  fontSize: 24,
                  fontWeight: FontWeight.bold,
                  color: AppColors.textDark,
                ),
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 8),
              const Text(
                'You can skip any field. More details\ncan improve accuracy.',
                style: TextStyle(fontSize: 14, color: AppColors.textMid),
                textAlign: TextAlign.center,
              ),

              const SizedBox(height: 32),

              // Height label
              const Text(
                'Height',
                style: TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w500,
                  color: AppColors.textMid,
                ),
              ),
              const SizedBox(height: 8),

              // Height fields
              Row(
                children: [
                  Expanded(
                    child: TextFormField(
                      controller: _heightFtController,
                      keyboardType: TextInputType.number,
                      decoration: _fieldDecoration(
                        label: 'Feet',
                        hint: 'e.g. 5',
                        icon: Icons.height,
                        suffix: 'ft',
                      ),
                      validator: (value) {
                        final text = value?.trim() ?? '';
                        if (text.isEmpty && _heightInController.text.trim().isEmpty) return null;
                        final h = double.tryParse(text);
                        if (h == null || h < 1 || h > 8) return 'Invalid';
                        return null;
                      },
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: TextFormField(
                      controller: _heightInController,
                      keyboardType: TextInputType.number,
                      decoration: _fieldDecoration(
                        label: 'Inches',
                        hint: 'e.g. 10',
                        icon: Icons.straighten,
                        suffix: 'in',
                      ),
                      validator: (value) {
                        final text = value?.trim() ?? '';
                        if (text.isEmpty) return null;
                        final i = double.tryParse(text);
                        if (i == null || i < 0 || i > 11) return 'Invalid';
                        if (_heightFtController.text.trim().isEmpty) return 'Feet required';
                        return null;
                      },
                    ),
                  ),
                ],
              ),

              const SizedBox(height: 16),

              // Weight
              TextFormField(
                controller: _weightController,
                keyboardType: TextInputType.number,
                decoration: _fieldDecoration(
                  label: 'Weight (lbs)',
                  hint: 'e.g. 160',
                  icon: Icons.monitor_weight_outlined,
                  suffix: 'lbs',
                ),
                validator: (value) {
                  final text = value?.trim() ?? '';
                  if (text.isEmpty) return null;
                  final w = double.tryParse(text);
                  if (w == null || w < 50 || w > 1000) return 'Invalid';
                  return null;
                },
              ),

              const SizedBox(height: 16),

              // Age
              TextFormField(
                controller: _ageController,
                keyboardType: TextInputType.number,
                decoration: _fieldDecoration(
                  label: 'Age (optional)',
                  hint: 'e.g. 21',
                  icon: Icons.cake_outlined,
                ),
                validator: (value) {
                  final text = value?.trim() ?? '';
                  if (text.isEmpty) return null;
                  final age = double.tryParse(text);
                  if (age == null || age < 1 || age > 120) return 'Invalid';
                  return null;
                },
              ),

              const SizedBox(height: 16),

              // Sex dropdown
              DropdownButtonFormField<String>(
                value: _selectedSex,
                decoration: _fieldDecoration(
                  label: 'Sex (optional)',
                  hint: 'select',
                  icon: Icons.person_outline,
                ),
                dropdownColor: Colors.white,
                style: const TextStyle(color: AppColors.textDark, fontSize: 14),
                items: _sexOptions
                    .map((sex) => DropdownMenuItem(value: sex, child: Text(sex)))
                    .toList(),
                onChanged: (value) => setState(() => _selectedSex = value),
              ),

              const SizedBox(height: 16),

              // Button
              SizedBox(
                width: double.infinity,
                child: ElevatedButton(
                  onPressed: _continue,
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
                  child: const Text('Continue to Photos'),
                ),
              ),

              const SizedBox(height: 16),
            ],
          ),
        ),
      ),
    );
  }
}