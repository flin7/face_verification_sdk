import 'dart:typed_data';

import 'package:camera/camera.dart';

import 'types.dart';

enum FrameFormat { yuv420, nv21, nv12, bgra8888, jpeg }

final class CameraPlane {
  const CameraPlane(
    this.bytes, {
    required this.rowStride,
    required this.pixelStride,
  });
  final Uint8List bytes;
  final int rowStride;
  final int pixelStride;
}

final class CameraFrame {
  const CameraFrame({
    required this.width,
    required this.height,
    required this.format,
    required this.planes,
    required this.rotation,
    required this.mirrored,
    required this.timestamp,
  });

  /// Adapter for Flutter camera. Supply an explicit [format] if a camera
  /// implementation reports a vendor-specific raw format.
  factory CameraFrame.fromCameraImage(
    CameraImage image, {
    required int rotation,
    required bool mirrored,
    required Duration timestamp,
    FrameFormat? format,
  }) {
    final pixelFormat =
        format ??
        (image.format.raw == 2000 ? FrameFormat.jpeg : null) ??
        switch (image.format.group) {
          ImageFormatGroup.yuv420 when image.planes.length == 3 =>
            FrameFormat.yuv420,
          ImageFormatGroup.nv21 => FrameFormat.nv21,
          ImageFormatGroup.bgra8888 => FrameFormat.bgra8888,
          ImageFormatGroup.jpeg => FrameFormat.jpeg,
          _ => throw const SdkException(
            SdkErrorCode.invalidFrame,
            'Unsupported camera image format.',
          ),
        };
    return CameraFrame(
      width: image.width,
      height: image.height,
      format: pixelFormat,
      rotation: rotation,
      mirrored: mirrored,
      timestamp: timestamp,
      planes: [
        for (var index = 0; index < image.planes.length; index++)
          CameraPlane(
            image.planes[index].bytes,
            rowStride: image.planes[index].bytesPerRow,
            pixelStride:
                image.planes[index].bytesPerPixel ??
                (pixelFormat == FrameFormat.bgra8888
                    ? 4
                    : ((pixelFormat == FrameFormat.nv12 ||
                                  pixelFormat == FrameFormat.nv21) &&
                              index == 1
                          ? 2
                          : 1)),
          ),
      ],
    );
  }

  final int width;
  final int height;
  final FrameFormat format;
  final List<CameraPlane> planes;

  /// Clockwise rotation required after decoding (including JPEG EXIF orientation).
  final int rotation;

  /// Whether the upright buffer needs a horizontal flip to undo mirroring.
  final bool mirrored;
  final Duration timestamp;
}
