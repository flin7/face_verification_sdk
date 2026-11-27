import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:isolate';

import 'package:crypto/crypto.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;

import 'camera_frame.dart';
import 'decision.dart';
import 'native.dart';
import 'pixels.dart';
import 'types.dart';

const _assetRoot = 'packages/face_verification_sdk/assets/models/';
const _modelUnavailable = SdkException(
  SdkErrorCode.modelUnavailable,
  'The bundled models are missing, corrupt, or incompatible.',
);
const _inferenceFailed = SdkException(
  SdkErrorCode.inferenceFailed,
  'The inference worker stopped unexpectedly.',
);

final class FaceVerificationSdk {
  FaceVerificationSdk._(this._worker);

  final _Worker _worker;
  FaceVerificationSession? _active;
  bool _starting = false;
  bool _disposed = false;

  static Future<FaceVerificationSdk> initialize() async {
    if (!Platform.isAndroid &&
        !Platform.isIOS &&
        Platform.operatingSystem != 'ohos') {
      throw const SdkException(
        SdkErrorCode.unsupportedPlatform,
        'Requires Android, iOS or HarmonyOS.',
      );
    }
    final List<TransferableTypedData> models = [];
    try {
      final manifest =
          jsonDecode(await rootBundle.loadString('${_assetRoot}manifest.json'))
              as Map<String, dynamic>;
      if (manifest['format'] != 1) throw _modelUnavailable;
      final hashes = manifest['sha256'] as Map<String, dynamic>;
      for (final model in modelNames) {
        for (final extension in ['param', 'bin']) {
          final key = '$model.$extension';
          final data = await rootBundle.load('$_assetRoot$key');
          final bytes = data.buffer.asUint8List(
            data.offsetInBytes,
            data.lengthInBytes,
          );
          if (bytes.isEmpty || sha256.convert(bytes).toString() != hashes[key])
            throw _modelUnavailable;
          models.add(TransferableTypedData.fromList([bytes]));
        }
      }
    } catch (_) {
      throw _modelUnavailable;
    }
    final worker = await _Worker.start();
    try {
      await worker.call('initialize', models);
      return FaceVerificationSdk._(worker);
    } catch (_) {
      await worker.close();
      rethrow;
    }
  }

  Future<FaceVerificationSession> startSession(
    Uint8List referenceImageBytes,
    VerificationConfig config, {
    bool includeReferencePreview = false,
  }) async {
    if (_disposed || _starting || _active != null) {
      throw StateError('The SDK is closed or already has an active session.');
    }
    if (referenceImageBytes.isEmpty ||
        referenceImageBytes.length > 24 * 1024 * 1024) {
      throw const SdkException(
        SdkErrorCode.invalidReference,
        'Invalid reference image size.',
      );
    }
    _starting = true;
    try {
      final preview =
          await _worker.call('begin', (
                TransferableTypedData.fromList([referenceImageBytes]),
                config,
                includeReferencePreview,
              ))
              as TransferableTypedData?;
      if (_disposed)
        throw StateError('The SDK was disposed during session creation.');
      final session = FaceVerificationSession._(
        _worker,
        config.timeout,
        preview?.materialize().asUint8List(),
        (completed) {
          if (identical(_active, completed)) _active = null;
        },
      );
      _active = session;
      return session;
    } finally {
      _starting = false;
    }
  }

  Future<void> dispose() async {
    if (_disposed) return;
    _disposed = true;
    _active?.cancel();
    await _worker.close();
  }
}

final class FaceVerificationSession {
  FaceVerificationSession._(
    this._worker,
    Duration timeout,
    this.referencePreviewPng,
    this._onEnd,
  ) {
    _timer = Timer(
      timeout,
      () => _end(
        const VerificationResult(
          outcome: VerificationOutcome.insufficientEvidence,
        ),
      ),
    );
  }

  final _Worker _worker;

  /// Lossless preview of the exact RGB input, when requested at session start.
  final Uint8List? referencePreviewPng;
  final void Function(FaceVerificationSession) _onEnd;
  final _events = StreamController<VerificationEvent>.broadcast();
  final _result = Completer<VerificationResult>();
  late final Timer _timer;
  Duration? _lastTimestamp;
  bool _busy = false;

  Stream<VerificationEvent> get events => _events.stream;
  Future<VerificationResult> get result => _result.future;

  /// Returns false for a closed session, backpressure, or a throttled frame.
  /// Throws on invalid layout or an out-of-order timestamp.
  bool submitFrame(CameraFrame frame) {
    if (_result.isCompleted || _busy) return false;
    final last = _lastTimestamp;
    if (last != null) {
      if (frame.timestamp <= last) {
        throw const SdkException(
          SdkErrorCode.invalidFrame,
          'Frame timestamps must be strictly increasing.',
        );
      }
      if (frame.timestamp - last < const Duration(milliseconds: 100))
        return false;
    }
    validateFrame(frame);
    final data = _FrameMessage(frame);
    _lastTimestamp = frame.timestamp;
    _busy = true;
    unawaited(_consume(data));
    return true;
  }

  void cancel() =>
      _end(const VerificationResult(outcome: VerificationOutcome.cancelled));

  Future<void> _consume(_FrameMessage frame) async {
    try {
      final reply = await _worker.call('frame', frame) as _FrameReply;
      if (_result.isCompleted) return;
      _events.add(reply.current);
      final outcome = reply.outcome;
      if (outcome != null) {
        _end(
          VerificationResult(
            outcome: outcome,
            evidence: reply.evidence ?? reply.current,
            jpegBytes: reply.jpeg?.materialize().asUint8List(),
          ),
        );
      }
    } catch (error) {
      _end(
        VerificationResult(
          outcome: VerificationOutcome.error,
          error: error is SdkException ? error : _inferenceFailed,
        ),
      );
    } finally {
      _busy = false;
    }
  }

  void _end(VerificationResult result) {
    if (_result.isCompleted) return;
    _timer.cancel();
    unawaited(
      _worker.call('clear', null).then<void>((_) {}, onError: (Object _) {}),
    );
    _onEnd(this);
    unawaited(_events.close());
    _result.complete(result);
  }
}

final class _FrameMessage {
  _FrameMessage(CameraFrame frame)
    : width = frame.width,
      height = frame.height,
      rotation = frame.rotation,
      mirrored = frame.mirrored,
      format = frame.format,
      timestamp = frame.timestamp,
      planes = [
        for (final plane in frame.planes)
          (
            TransferableTypedData.fromList([plane.bytes]),
            plane.rowStride,
            plane.pixelStride,
          ),
      ];

  final int width, height, rotation;
  final bool mirrored;
  final FrameFormat format;
  final Duration timestamp;
  final List<(TransferableTypedData, int, int)> planes;

  CameraFrame toFrame() => CameraFrame(
    width: width,
    height: height,
    format: format,
    rotation: rotation,
    mirrored: mirrored,
    timestamp: timestamp,
    planes: [
      for (final (bytes, row, pixel) in planes)
        CameraPlane(
          bytes.materialize().asUint8List(),
          rowStride: row,
          pixelStride: pixel,
        ),
    ],
  );
}

final class _FrameReply {
  const _FrameReply(this.current, this.outcome, this.evidence, this.jpeg);
  final VerificationEvent current;
  final VerificationOutcome? outcome;
  final VerificationEvent? evidence;
  final TransferableTypedData? jpeg;
}

final class _Worker {
  _Worker._(this._receivePort) {
    _receivePort.listen((message) {
      if (message is SendPort) {
        _send = message;
        _ready.complete();
      } else if (message is (int, Object?, SdkException?)) {
        final pending = _pending.remove(message.$1);
        if (message.$3 case final error?) {
          pending?.completeError(error);
        } else {
          pending?.complete(message.$2);
        }
      } else {
        _stop();
      }
    });
  }

  final ReceivePort _receivePort;
  final _ready = Completer<void>();
  final _pending = <int, Completer<Object?>>{};
  Isolate? _isolate;
  SendPort? _send;
  int _nextId = 0;
  bool _stopped = false;
  bool _closing = false;

  static Future<_Worker> start() async {
    final receive = ReceivePort();
    final worker = _Worker._(receive);
    try {
      worker._isolate = await Isolate.spawn(
        _serve,
        receive.sendPort,
        onExit: receive.sendPort,
        onError: receive.sendPort,
      );
      await worker._ready.future.timeout(const Duration(seconds: 10));
      return worker;
    } catch (_) {
      worker._stop();
      throw _inferenceFailed;
    }
  }

  Future<Object?> call(String method, Object? data) async {
    if (_stopped || _closing && method != 'dispose') throw _inferenceFailed;
    final id = _nextId++;
    final pending = _pending[id] = Completer<Object?>();
    _send!.send((id, method, data));
    return pending.future;
  }

  Future<void> close() async {
    if (_stopped || _closing) return;
    _closing = true;
    try {
      await call('dispose', null);
    } catch (_) {
      // The exit listener has already failed outstanding work.
    } finally {
      _stop();
    }
  }

  void _stop() {
    if (_stopped) return;
    _stopped = true;
    _isolate?.kill(priority: Isolate.immediate);
    _receivePort.close();
    if (!_ready.isCompleted) _ready.completeError(_inferenceFailed);
    for (final pending in _pending.values) {
      pending.completeError(_inferenceFailed);
    }
    _pending.clear();
  }
}

void _serve(SendPort reply) {
  final requests = ReceivePort();
  NativeEngine? engine;
  DecisionWindow? window;
  ({Duration start, double quality, VerificationEvent event, img.Image image})?
  best;
  reply.send(requests.sendPort);
  requests.listen((message) {
    final (id, method, data) = message as (int, String, Object?);
    try {
      Object? response;
      switch (method) {
        case 'initialize':
          engine = NativeEngine([
            for (final model in data as List<TransferableTypedData>)
              model.materialize().asUint8List(),
          ]);
        case 'begin':
          final (photo, config, includePreview) =
              data as (TransferableTypedData, VerificationConfig, bool);
          final reference = decodeReference(photo.materialize().asUint8List());
          final observed = engine!.analyze(reference, reference: true);
          switch (observed.status) {
            case FrameStatus.noFace:
              throw const SdkException(
                SdkErrorCode.referenceNoFace,
                'No face in the reference photo.',
              );
            case FrameStatus.multipleFaces:
              throw const SdkException(
                SdkErrorCode.referenceMultipleFaces,
                'More than one face in the reference photo.',
              );
            case FrameStatus.lowQuality:
              throw const SdkException(
                SdkErrorCode.referenceLowQuality,
                'Reference face is too small, clipped, or unclear.',
              );
            case FrameStatus.accepted:
              if (includePreview) {
                response = TransferableTypedData.fromList([
                  encodeReferencePreview(reference),
                ]);
              }
              window = DecisionWindow(config, observed.embedding!);
          }
        case 'frame':
          final frame = (data as _FrameMessage).toFrame();
          final image = cameraRgb(frame);
          final observation = engine!.analyze(image);
          final active = window!;
          final decision = active.add(observation, frame.timestamp);
          final first = active.firstTimestamp;
          final candidate = best;
          if (candidate != null && candidate.start != first) best = null;
          if (first != null &&
              decision.event.similarity! >= active.config.matchThreshold &&
              decision.event.liveScore! >= active.config.liveThreshold &&
              observation.quality >
                  (best?.quality ?? double.negativeInfinity)) {
            best = (
              start: first,
              quality: observation.quality,
              event: decision.event,
              image: image,
            );
          }
          if (decision.outcome == VerificationOutcome.passed) {
            final selected = best!;
            final evidence = VerificationEvent(
              frameStatus: selected.event.frameStatus,
              liveness: LivenessState.live,
              similarity: selected.event.similarity,
              liveScore: selected.event.liveScore,
              leftEye: selected.event.leftEye,
              rightEye: selected.event.rightEye,
            );
            response = _FrameReply(
              decision.event,
              decision.outcome,
              evidence,
              TransferableTypedData.fromList([
                img.encodeJpg(selected.image, quality: 92),
              ]),
            );
          } else {
            response = _FrameReply(
              decision.event,
              decision.outcome,
              null,
              null,
            );
          }
        case 'clear':
          window = null;
          best = null;
        case 'dispose':
          window = null;
          best = null;
          engine?.close();
          requests.close();
        default:
          throw StateError('Unknown worker command.');
      }
      reply.send((id, response, null));
    } on SdkException catch (error) {
      reply.send((id, null, error));
    } catch (_) {
      reply.send((id, null, _inferenceFailed));
    }
  });
}
