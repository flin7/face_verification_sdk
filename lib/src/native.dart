import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:image/image.dart' as img;

import 'types.dart';

const modelNames = ['yunet', 'sface', 'fas1', 'fas2', 'mesh'];
const embeddingSize = 128;

final class NativeObservation extends Struct {
  @Int32()
  external int faces;
  @Int32()
  external int usable;
  @Float()
  external double quality;
  @Float()
  external double liveScore;
  @Float()
  external double leftRatio;
  @Float()
  external double rightRatio;
  @Array(4)
  external Array<Float> box;
  @Array(128)
  external Array<Float> embedding;
}

typedef _LoadNative =
    Int32 Function(
      Pointer<Void>,
      Int32,
      Pointer<Uint8>,
      Uint32,
      Pointer<Uint8>,
      Uint32,
    );
typedef _LoadDart =
    int Function(Pointer<Void>, int, Pointer<Uint8>, int, Pointer<Uint8>, int);
typedef _AnalyzeNative =
    Int32 Function(
      Pointer<Void>,
      Pointer<Uint8>,
      Int32,
      Int32,
      Int32,
      Pointer<NativeObservation>,
    );
typedef _AnalyzeDart =
    int Function(
      Pointer<Void>,
      Pointer<Uint8>,
      int,
      int,
      int,
      Pointer<NativeObservation>,
    );

final class Observation {
  const Observation({
    required this.status,
    this.quality = 0,
    this.liveScore,
    this.leftRatio,
    this.rightRatio,
    this.box,
    this.embedding,
  });

  final FrameStatus status;
  final double quality;
  final double? liveScore;
  final double? leftRatio;
  final double? rightRatio;
  final List<double>? box;
  final Float32List? embedding;
}

final class NativeEngine {
  NativeEngine(List<Uint8List> files, {String? libraryPath}) {
    try {
      final lib = libraryPath != null
          ? DynamicLibrary.open(libraryPath)
          : Platform.isIOS
          ? DynamicLibrary.process()
          : DynamicLibrary.open('libface_verification_sdk.so');
      final version = lib.lookupFunction<Uint32 Function(), int Function()>(
        'fv_abi_version',
      );
      if (version() != 1) throw StateError('Unsupported native ABI');
      final create = lib
          .lookupFunction<Pointer<Void> Function(), Pointer<Void> Function()>(
            'fv_create',
          );
      _destroy = lib
          .lookupFunction<
            Void Function(Pointer<Void>),
            void Function(Pointer<Void>)
          >('fv_destroy');
      _analyze = lib.lookupFunction<_AnalyzeNative, _AnalyzeDart>('fv_analyze');
      final load = lib.lookupFunction<_LoadNative, _LoadDart>('fv_load');
      _handle = create();
      if (_handle == nullptr)
        throw StateError('Cannot initialize inference engine.');
      for (var i = 0; i < modelNames.length; i++) {
        final param = files[2 * i];
        final weights = files[2 * i + 1];
        final paramPtr = calloc<Uint8>(param.length);
        final weightsPtr = calloc<Uint8>(weights.length);
        try {
          paramPtr.asTypedList(param.length).setAll(0, param);
          weightsPtr.asTypedList(weights.length).setAll(0, weights);
          if (load(
                _handle,
                i,
                paramPtr,
                param.length,
                weightsPtr,
                weights.length,
              ) !=
              0) {
            throw StateError('Cannot load ${modelNames[i]}.');
          }
        } finally {
          calloc.free(weightsPtr);
          calloc.free(paramPtr);
        }
      }
    } catch (_) {
      close();
      throw const SdkException(
        SdkErrorCode.modelUnavailable,
        'Native library or model bundle could not be loaded.',
      );
    }
  }

  Pointer<Void> _handle = nullptr;
  late final void Function(Pointer<Void>) _destroy;
  late final _AnalyzeDart _analyze;

  Observation analyze(img.Image image, {bool reference = false}) {
    final rgb = image.getBytes(order: img.ChannelOrder.rgb);
    final input = calloc<Uint8>(rgb.length);
    final output = calloc<NativeObservation>();
    try {
      input.asTypedList(rgb.length).setAll(0, rgb);
      if (_analyze(
            _handle,
            input,
            image.width,
            image.height,
            reference ? 1 : 0,
            output,
          ) !=
          0) {
        throw const SdkException(
          SdkErrorCode.inferenceFailed,
          'The native engine could not analyze the image.',
        );
      }
      final result = output.ref;
      if (result.faces == 0)
        return const Observation(status: FrameStatus.noFace);
      if (result.faces != 1)
        return const Observation(status: FrameStatus.multipleFaces);
      if (result.usable == 0)
        return const Observation(status: FrameStatus.lowQuality);
      return Observation(
        status: FrameStatus.accepted,
        quality: result.quality,
        liveScore: result.liveScore.isFinite ? result.liveScore : null,
        leftRatio: result.leftRatio.isFinite ? result.leftRatio : null,
        rightRatio: result.rightRatio.isFinite ? result.rightRatio : null,
        box: [for (var index = 0; index < 4; index++) result.box[index]],
        embedding: Float32List.fromList([
          for (var index = 0; index < embeddingSize; index++)
            result.embedding[index],
        ]),
      );
    } finally {
      calloc.free(output);
      calloc.free(input);
    }
  }

  void close() {
    if (_handle == nullptr) return;
    _destroy(_handle);
    _handle = nullptr;
  }
}
