import 'dart:async';
import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:isolate';

import 'package:crypto/crypto.dart';
import 'package:face_verification_sdk/src/camera_frame.dart';
import 'package:face_verification_sdk/src/native.dart';
import 'package:face_verification_sdk/src/pixels.dart' as current;
import 'package:face_verification_sdk/src/types.dart';
import 'package:flutter_test/flutter_test.dart';

import 'baseline_010.dart' as old;

const root = 'tool/benchmark';
const warmup = 6;
typedef Request = (FrameFormat, bool, List<TransferableTypedData>, bool);
typedef Measurement = ({
  int preprocess,
  int inference,
  List<Object?>? evidence,
});

CameraFrame unpack(FrameFormat format, List<TransferableTypedData> data) {
  final jpeg = format == FrameFormat.jpeg;
  final bgra = format == FrameFormat.bgra8888;
  return CameraFrame(
    width: jpeg ? 1280 : 720,
    height: jpeg ? 720 : 1280,
    rotation: jpeg ? 0 : 90,
    mirrored: false,
    format: format,
    timestamp: Duration.zero,
    planes: [
      for (var i = 0; i < data.length; i++)
        CameraPlane(
          data[i].materialize().asUint8List(),
          rowStride: jpeg
              ? 0
              : bgra
              ? 2880
              : i == 0
              ? 720
              : 360,
          pixelStride: bgra ? 4 : 1,
        ),
    ],
  );
}

void worker((SendPort, String) args) {
  final (out, library) = args;
  // Load a bundled shared ncnn from beside the wrapper on Windows.
  final dependency = File('${File(library).parent.path}/ncnn.dll');
  final ncnn = Platform.isWindows && dependency.existsSync()
      ? DynamicLibrary.open(dependency.absolute.path)
      : null;
  final engine = NativeEngine([
    for (final name in modelNames)
      for (final ext in ['param', 'bin'])
        File('assets/models/$name.$ext').readAsBytesSync(),
  ], libraryPath: library);
  final requests = ReceivePort();
  out.send(requests.sendPort);
  requests.listen((message) {
    if (message == null) {
      engine.close();
      ncnn?.close();
      requests.close();
      return;
    }
    final (format, baseline, planes, check) = message as Request;
    final frame = unpack(format, planes);
    final clock = Stopwatch()..start();
    final image = (baseline ? old.cameraRgb : current.cameraRgb)(frame);
    final pixels = clock.elapsedMicroseconds;
    final observation = engine.analyze(image);
    final inference = clock.elapsedMicroseconds - pixels;
    if (observation.status != FrameStatus.accepted ||
        observation.liveScore == null ||
        observation.leftRatio == null ||
        observation.rightRatio == null ||
        observation.embedding?.length != embeddingSize) {
      throw StateError('Incomplete single-face inference for ${format.name}');
    }
    final Measurement result = (
      preprocess: pixels,
      inference: inference,
      evidence: check
          ? [
              image.width,
              image.height,
              sha256.convert(image.toUint8List()).toString(),
              observation.status.index,
              observation.quality,
              observation.liveScore,
              observation.leftRatio,
              observation.rightRatio,
              ...observation.box!,
              ...observation.embedding!,
            ]
          : null,
    );
    out.send(result);
  });
}

Map<String, double> percentiles(List<int> samples) {
  final sorted = samples.toList()..sort();
  double ms(double q) => sorted[(q * sorted.length).ceil() - 1] / 1000;
  return {'p50_ms': ms(0.50), 'p95_ms': ms(0.95)};
}

void main() {
  test('paired SDK 0.1.0 and current single-frame pipeline', () async {
    final library = File(
      Platform.environment['FACE_BENCH_LIBRARY'] ??
          '$root/windows-x64/face_verification_sdk.dll',
    ).absolute;
    expect(
      library.existsSync(),
      true,
      reason: 'Set FACE_BENCH_LIBRARY to a host library.',
    );
    final count = int.parse(Platform.environment['FACE_BENCH_SAMPLES'] ?? '50');
    expect(count, greaterThan(0));
    final manifest =
        jsonDecode(File('$root/fixtures/sha256.json').readAsStringSync())
            as Map<String, dynamic>;
    final replies = ReceivePort();
    final messages = StreamIterator<dynamic>(replies);
    Future<T> next<T>() async {
      if (!await messages.moveNext() || messages.current is! T) {
        throw StateError('Benchmark worker stopped: ${messages.current}');
      }
      return messages.current as T;
    }

    final isolate = await Isolate.spawn(
      worker,
      (replies.sendPort, library.path),
      onError: replies.sendPort,
      onExit: replies.sendPort,
    );
    try {
      final requests = await next<SendPort>();
      for (final format in [
        FrameFormat.bgra8888,
        FrameFormat.yuv420,
        FrameFormat.jpeg,
      ]) {
        final extensions = switch (format) {
          FrameFormat.bgra8888 => ['bgra'],
          FrameFormat.yuv420 => ['y', 'u', 'v'],
          _ => ['jpg'],
        };
        final planes = [
          for (final ext in extensions)
            File('$root/fixtures/frame.$ext').readAsBytesSync(),
        ];
        for (var i = 0; i < planes.length; i++) {
          expect(
            sha256.convert(planes[i]).toString(),
            manifest['frame.${extensions[i]}'],
          );
        }
        final runs = {
          for (final baseline in [true, false])
            baseline: <({int preprocess, int inference, int total})>[],
        };
        List<Object?>? reference;
        for (var i = -warmup; i < count; i++) {
          for (final baseline in i.isEven ? [true, false] : [false, true]) {
            final clock = Stopwatch()..start();
            final Request request = (
              format,
              baseline,
              [
                for (final p in planes) TransferableTypedData.fromList([p]),
              ],
              i < 0,
            );
            requests.send(request);
            final sample = await next<Measurement>();
            final total = clock.elapsedMicroseconds;
            if (i < 0) {
              reference ??= sample.evidence!;
              expect(sample.evidence, orderedEquals(reference));
            } else {
              runs[baseline]!.add((
                preprocess: sample.preprocess,
                inference: sample.inference,
                total: total,
              ));
            }
          }
        }
        for (final entry in runs.entries) {
          final times = entry.value;
          print(
            jsonEncode({
              'format': format.name,
              'version': entry.key ? '0.1.0' : 'current',
              'samples': count,
              'preprocess': percentiles([for (final t in times) t.preprocess]),
              'inference': percentiles([for (final t in times) t.inference]),
              'round_trip': percentiles([for (final t in times) t.total]),
            }),
          );
        }
      }
      requests.send(null);
      await next<Null>();
    } finally {
      isolate.kill(priority: Isolate.immediate);
      await messages.cancel();
      replies.close();
    }
  }, timeout: const Timeout(Duration(minutes: 15)));
}
