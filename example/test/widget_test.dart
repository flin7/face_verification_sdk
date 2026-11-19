import 'package:face_verification_example/main.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets('can start by choosing a reference photo', (tester) async {
    await tester.pumpWidget(const MaterialApp(home: VerificationDemo()));
    expect(find.text('选择参考照片并核验'), findsOneWidget);
  });
}
