import 'dart:typed_data';

import 'package:face_verification_sdk/face_verification_sdk.dart';
import 'package:face_verification_sdk/src/pixels.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

void main() {
  test('BGRA row padding, clockwise rotation and mirroring', () {
    final frame = CameraFrame(
      width: 2,
      height: 2,
      format: FrameFormat.bgra8888,
      planes: [
        CameraPlane(
          Uint8List.fromList([
            0,
            0,
            255,
            255,
            0,
            255,
            0,
            255,
            99,
            99,
            255,
            0,
            0,
            255,
            255,
            255,
            255,
            255,
            99,
            99,
          ]),
          rowStride: 10,
          pixelStride: 4,
        ),
      ],
      rotation: 90,
      mirrored: true,
      timestamp: Duration.zero,
    );
    final rgb = cameraRgb(frame);
    expect(rgb.getBytes(order: img.ChannelOrder.rgb), [
      255,
      0,
      0,
      0,
      0,
      255,
      0,
      255,
      0,
      255,
      255,
      255,
    ]);
  });

  test('separate strided YUV and packed NV21 decode the same colors', () {
    final yPlane = Uint8List.fromList([120, 120, 120, 120]);
    final packed = CameraFrame(
      width: 2,
      height: 2,
      format: FrameFormat.nv21,
      planes: [
        CameraPlane(
          Uint8List.fromList([...yPlane, 240, 90]),
          rowStride: 2,
          pixelStride: 1,
        ),
      ],
      rotation: 0,
      mirrored: false,
      timestamp: Duration.zero,
    );
    final planar = CameraFrame(
      width: 2,
      height: 2,
      format: FrameFormat.yuv420,
      planes: [
        CameraPlane(yPlane, rowStride: 2, pixelStride: 1),
        CameraPlane(Uint8List.fromList([90]), rowStride: 2, pixelStride: 2),
        CameraPlane(Uint8List.fromList([240]), rowStride: 2, pixelStride: 2),
      ],
      rotation: 0,
      mirrored: false,
      timestamp: Duration.zero,
    );
    expect(cameraRgb(packed).getBytes(), cameraRgb(planar).getBytes());
    expect(cameraRgb(planar).getPixel(0, 0).r, greaterThan(200));
  });

  test('truncated frame and corrupt reference photo are rejected', () {
    final frame = CameraFrame(
      width: 2,
      height: 2,
      format: FrameFormat.bgra8888,
      planes: [CameraPlane(Uint8List(15), rowStride: 8, pixelStride: 4)],
      rotation: 0,
      mirrored: false,
      timestamp: Duration.zero,
    );
    expect(() => validateFrame(frame), throwsA(isA<SdkException>()));
    expect(
      () => decodeReference(Uint8List.fromList([1, 2, 3])),
      throwsA(isA<SdkException>()),
    );
  });

  test(
    'single JPEG stream plane supports decoded size and clockwise rotation',
    () {
      final source = img.Image(width: 16, height: 8, numChannels: 3);
      source.exif.imageIfd.orientation = 6;
      final frame = CameraFrame(
        width: 16,
        height: 8,
        format: FrameFormat.jpeg,
        planes: [
          CameraPlane(img.encodeJpg(source), rowStride: 0, pixelStride: 0),
        ],
        rotation: 90,
        mirrored: false,
        timestamp: Duration.zero,
      );
      final rgb = cameraRgb(frame);
      expect((rgb.width, rgb.height), (16, 8));
      expect(rgb.exif.imageIfd.hasOrientation, isFalse);
    },
  );
}
