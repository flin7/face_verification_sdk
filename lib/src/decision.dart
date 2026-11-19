import 'dart:math' as math;
import 'dart:typed_data';

import 'native.dart';
import 'types.dart';

typedef Decision = ({VerificationEvent event, VerificationOutcome? outcome});

final class DecisionWindow {
  DecisionWindow(this.config, this.reference);

  final VerificationConfig config;
  final Float32List reference;
  final _observations = <_Evidence>[];
  static const _minimumSamples = 5;
  static const _minimumDuration = Duration(milliseconds: 400);
  static const _maximumGap = Duration(milliseconds: 750);
  static const _maximumDuration = Duration(seconds: 2);

  void clear() => _observations.clear();

  Decision add(Observation observation, Duration timestamp) {
    if (observation.status != FrameStatus.accepted) {
      clear();
      return (
        event: VerificationEvent(
          frameStatus: observation.status,
          liveness: LivenessState.pending,
        ),
        outcome: null,
      );
    }
    final similarity = _cosine(reference, observation.embedding!);
    final liveScore = observation.liveScore;
    final left = _eye(observation.leftRatio);
    final right = _eye(observation.rightRatio);
    if (_observations.isNotEmpty) {
      final previous = _observations.last;
      final elapsed = timestamp - previous.timestamp;
      if (elapsed <= Duration.zero ||
          elapsed > _maximumGap ||
          timestamp - _observations.first.timestamp > _maximumDuration ||
          _iou(previous.observation.box!, observation.box!) < 0.30 ||
          _cosine(previous.observation.embedding!, observation.embedding!) <
              config.matchThreshold ||
          _cosine(
                _observations.first.observation.embedding!,
                observation.embedding!,
              ) <
              config.matchThreshold) {
        clear();
      }
    }
    // Missing PAD evidence breaks the qualifying sequence.
    if (liveScore == null) {
      clear();
    } else {
      _observations.add(_Evidence(observation, timestamp, similarity));
    }

    var liveness = liveScore == null
        ? LivenessState.inconclusive
        : LivenessState.pending;
    VerificationOutcome? outcome;
    if (_observations.length >= _minimumSamples &&
        timestamp - _observations.first.timestamp >= _minimumDuration) {
      if (_observations.every(
        (sample) => sample.observation.liveScore! <= config.attackThreshold,
      )) {
        liveness = LivenessState.suspectedAttack;
        outcome = VerificationOutcome.suspectedAttack;
      } else if (_observations.every(
        (sample) => sample.observation.liveScore! >= config.liveThreshold,
      )) {
        liveness = LivenessState.live;
        if (_observations.every(
          (sample) => sample.similarity >= config.matchThreshold,
        )) {
          outcome = VerificationOutcome.passed;
        } else if (_observations.every(
          (sample) => sample.similarity < config.matchThreshold,
        )) {
          outcome = VerificationOutcome.identityMismatch;
        }
      } else {
        liveness = LivenessState.inconclusive;
      }
    }
    return (
      event: VerificationEvent(
        frameStatus: observation.status,
        liveness: liveness,
        similarity: similarity,
        liveScore: liveScore,
        leftEye: left,
        rightEye: right,
      ),
      outcome: outcome,
    );
  }

  Duration? get firstTimestamp => _observations.firstOrNull?.timestamp;

  EyeState _eye(double? ratio) {
    if (ratio == null) return EyeState.unknown;
    if (ratio <= config.eyeClosedRatio) return EyeState.closed;
    if (ratio >= config.eyeOpenRatio) return EyeState.open;
    return EyeState.unknown;
  }
}

final class _Evidence {
  const _Evidence(this.observation, this.timestamp, this.similarity);
  final Observation observation;
  final Duration timestamp;
  final double similarity;
}

double _cosine(Float32List a, Float32List b) {
  // The native engine returns L2-normalized embeddings.
  var dot = 0.0;
  for (var i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
  }
  return dot.clamp(-1.0, 1.0);
}

double _iou(List<double> a, List<double> b) {
  final x = math.max(0.0, math.min(a[2], b[2]) - math.max(a[0], b[0]));
  final y = math.max(0.0, math.min(a[3], b[3]) - math.max(a[1], b[1]));
  final intersection = x * y;
  final union =
      (a[2] - a[0]) * (a[3] - a[1]) +
      (b[2] - b[0]) * (b[3] - b[1]) -
      intersection;
  return union <= 0 ? 0 : intersection / union;
}
