import 'dart:typed_data';

import 'package:face_verification_sdk/face_verification_sdk.dart';
import 'package:face_verification_sdk/src/decision.dart';
import 'package:face_verification_sdk/src/native.dart';
import 'package:flutter_test/flutter_test.dart';

Float32List feature(int index) => Float32List(128)..[index] = 1;

Observation observation({int identity = 0, double? live = 0.95}) => Observation(
  status: FrameStatus.accepted,
  quality: 1,
  liveScore: live,
  leftRatio: 0.08,
  rightRatio: 0.10,
  embedding: feature(identity),
  box: [0.1, 0.1, 0.8, 0.8],
);

DecisionWindow window() => DecisionWindow(
  VerificationConfig(
    matchThreshold: 0.5,
    liveThreshold: 0.8,
    attackThreshold: 0.25,
    eyeClosedRatio: 0.15,
    eyeOpenRatio: 0.2,
  ),
  feature(0),
);

void main() {
  test(
    'requires five continuous frames; double closed eyes are reported independently',
    () {
      final run = window();
      for (var i = 0; i < 4; i++) {
        final result = run.add(observation(), Duration(milliseconds: i * 100));
        expect(result.outcome, isNull);
      }
      final result = run.add(observation(), const Duration(milliseconds: 400));
      expect(result.outcome, VerificationOutcome.passed);
      expect(result.event.bothEyesClosed, isTrue);
    },
  );

  test('distinguishes live impostor and presentation attack', () {
    for (final (identity, live, expected) in [
      (1, 0.95, VerificationOutcome.identityMismatch),
      (0, 0.12, VerificationOutcome.suspectedAttack),
    ]) {
      final run = window();
      Decision? last;
      for (var i = 0; i < 5; i++) {
        last = run.add(
          observation(identity: identity, live: live),
          Duration(milliseconds: i * 100),
        );
      }
      expect(last!.outcome, expected);
    }
  });

  test(
    'changing identity, multiple faces, gaps and missing PAD reset evidence',
    () {
      for (final (input, time) in [
        (observation(identity: 1), 400),
        (const Observation(status: FrameStatus.multipleFaces), 400),
        (observation(), 1200),
        (observation(live: null), 400),
      ]) {
        final run = window();
        for (var i = 0; i < 4; i++) {
          run.add(observation(), Duration(milliseconds: i * 100));
        }
        expect(run.add(input, Duration(milliseconds: time)).outcome, isNull);
        expect(
          run.add(observation(), Duration(milliseconds: time + 100)).outcome,
          isNull,
        );
      }
    },
  );

  test('mixed scores cannot pass a decision window', () {
    final run = window();
    for (var i = 0; i < 5; i++) {
      final result = run.add(
        observation(live: i == 2 ? 0.5 : 0.95),
        Duration(milliseconds: i * 100),
      );
      expect(result.outcome, isNull);
    }
  });
}
