import 'dart:typed_data';

enum EyeState { open, closed, unknown }

enum LivenessState { pending, live, suspectedAttack, inconclusive }

enum FrameStatus { noFace, multipleFaces, lowQuality, accepted }

enum VerificationOutcome {
  passed,
  identityMismatch,
  suspectedAttack,
  insufficientEvidence,
  cancelled,
  error,
}

enum SdkErrorCode {
  unsupportedPlatform,
  invalidReference,
  referenceNoFace,
  referenceMultipleFaces,
  referenceLowQuality,
  invalidCalibration,
  modelUnavailable,
  invalidFrame,
  inferenceFailed,
}

final class SdkException implements Exception {
  const SdkException(this.code, this.message);

  final SdkErrorCode code;
  final String message;

  @override
  String toString() => 'SdkException(${code.name}): $message';
}

final class VerificationConfig {
  VerificationConfig({
    required this.matchThreshold,
    required this.liveThreshold,
    required this.attackThreshold,
    required this.eyeClosedRatio,
    required this.eyeOpenRatio,
    this.timeout = const Duration(seconds: 10),
  }) {
    if (!matchThreshold.isFinite ||
        matchThreshold <= 0 ||
        matchThreshold >= 1 ||
        !attackThreshold.isFinite ||
        !liveThreshold.isFinite ||
        attackThreshold < 0 ||
        liveThreshold > 1 ||
        attackThreshold >= liveThreshold ||
        !eyeClosedRatio.isFinite ||
        !eyeOpenRatio.isFinite ||
        eyeClosedRatio <= 0 ||
        eyeOpenRatio >= 1 ||
        eyeClosedRatio >= eyeOpenRatio ||
        timeout < const Duration(seconds: 2)) {
      throw const SdkException(
        SdkErrorCode.invalidCalibration,
        'Invalid decision thresholds or session timeout.',
      );
    }
  }

  /// Calibrate the thresholds against the intended devices and operating conditions.
  final double matchThreshold;
  final double liveThreshold;
  final double attackThreshold;
  final double eyeClosedRatio;
  final double eyeOpenRatio;
  final Duration timeout;
}

final class VerificationEvent {
  const VerificationEvent({
    required this.frameStatus,
    required this.liveness,
    this.similarity,
    this.liveScore,
    this.leftEye = EyeState.unknown,
    this.rightEye = EyeState.unknown,
  });

  final FrameStatus frameStatus;
  final double? similarity;
  final double? liveScore;
  final LivenessState liveness;
  final EyeState leftEye;
  final EyeState rightEye;

  bool get bothEyesClosed =>
      leftEye == EyeState.closed && rightEye == EyeState.closed;
}

final class VerificationResult {
  const VerificationResult({
    required this.outcome,
    this.evidence,
    this.jpegBytes,
    this.error,
  });

  final VerificationOutcome outcome;
  final VerificationEvent? evidence;
  final Uint8List? jpegBytes;
  final SdkException? error;
}
