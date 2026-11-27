import 'dart:typed_data';

import 'package:face_verification_sdk/src/camera_frame.dart';
import 'package:face_verification_sdk/src/pixels.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

// Read by destination coordinates, independently of the streaming converter's
// source-coordinate traversal. Use asymmetric colors, odd sizes and padding.
int _value(int x, int y, int channel) =>
    (x * 137 + y * 61 + channel * 53) & 255;

CameraPlane _plane(
  int w,
  int h,
  int stride,
  int channels,
  int Function(int, int, int) sample,
) {
  final row = w * stride + 5;
  final padded = Uint8List(7 + row * h)..fillRange(0, 7 + row * h, 179);
  final bytes = Uint8List.sublistView(padded, 7);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      for (var c = 0; c < channels; c++) {
        bytes[y * row + x * stride + c] = sample(x, y, c);
      }
    }
  }
  return CameraPlane(bytes, rowStride: row, pixelStride: stride);
}

List<CameraPlane> _planes(FrameFormat format, int w, int h, bool packed) {
  if (format == FrameFormat.bgra8888) {
    return [_plane(w, h, 5, 4, _value)];
  }
  final cw = (w + 1) ~/ 2, ch = (h + 1) ~/ 2;
  int u(int x, int y) => _value(x, y, 1);
  int v(int x, int y) => _value(x, y, 2);
  final y = _plane(w, h, 2, 1, (x, y, _) => _value(x, y, 0));
  if (format == FrameFormat.yuv420) {
    return [
      y,
      _plane(cw, ch, 3, 1, (x, y, _) => u(x, y)),
      _plane(cw, ch, 4, 1, (x, y, _) => v(x, y)),
    ];
  }
  int chroma(int x, int y, int c) =>
      (c == 0) == (format == FrameFormat.nv12) ? u(x, y) : v(x, y);
  if (!packed) return [y, _plane(cw, ch, 4, 2, chroma)];
  final row = 2 * cw + 3;
  final buffer = Uint8List(row * (h + ch));
  for (var r = 0; r < h; r++) {
    for (var c = 0; c < w; c++) {
      buffer[r * row + c] = _value(c, r, 0);
    }
  }
  for (var r = 0; r < ch; r++) {
    for (var c = 0; c < 2 * cw; c++) {
      buffer[(h + r) * row + c] = chroma(c ~/ 2, r, c % 2);
    }
  }
  return [CameraPlane(buffer, rowStride: row, pixelStride: 1)];
}

void main() {
  test('raw buffers give the expected RGB for all layouts and orientations', () {
    for (final (w, h) in [(1, 1), (1, 4), (5, 1), (4, 6), (7, 5)]) {
      for (final (format, packed) in [
        (FrameFormat.bgra8888, false),
        (FrameFormat.yuv420, false),
        (FrameFormat.nv12, false),
        (FrameFormat.nv12, true),
        (FrameFormat.nv21, false),
        (FrameFormat.nv21, true),
      ]) {
        final planes = _planes(format, w, h, packed);
        for (final angle in [0, 90, 180, 270]) {
          for (final mirror in [false, true]) {
            final image = cameraRgb(
              CameraFrame(
                width: w,
                height: h,
                format: format,
                planes: planes,
                rotation: angle,
                mirrored: mirror,
                timestamp: Duration.zero,
              ),
            );
            final rotated = angle == 90 || angle == 270;
            expect((image.width, image.height), rotated ? (h, w) : (w, h));
            final expected = <int>[];
            for (var row = 0; row < image.height; row++) {
              for (var column = 0; column < image.width; column++) {
                final col = mirror ? image.width - 1 - column : column;
                final (x, y) = switch (angle) {
                  90 => (row, h - col - 1),
                  180 => (w - col - 1, h - row - 1),
                  270 => (w - row - 1, col),
                  _ => (col, row),
                };
                if (format == FrameFormat.bgra8888) {
                  expected.addAll([
                    for (final c in [2, 1, 0]) _value(x, y, c),
                  ]);
                } else {
                  final l = 298 * (_value(x, y, 0) - 16).clamp(0, 255);
                  final u = _value(x ~/ 2, y ~/ 2, 1) - 128;
                  final v = _value(x ~/ 2, y ~/ 2, 2) - 128;
                  for (final value in [
                    l + 409 * v,
                    l - 100 * u - 208 * v,
                    l + 516 * u,
                  ]) {
                    expected.add(((value + 128) >> 8).clamp(0, 255));
                  }
                }
              }
            }
            expect(
              image.getBytes(),
              expected,
              reason:
                  '$format packed=$packed ${w}x$h angle=$angle mirror=$mirror',
            );
          }
        }
      }
    }
  });

  test(
    'JPEG stream matches the previous pixel pipeline for all EXIF orientations',
    () {
      final source = img.Image(width: 19, height: 13, numChannels: 3);
      for (final p in source) {
        p.setRgb(_value(p.x, p.y, 0), _value(p.x, p.y, 1), _value(p.x, p.y, 2));
      }
      for (var exif = 1; exif <= 8; exif++) {
        source.exif.imageIfd.orientation = exif;
        final jpeg = img.encodeJpg(source);
        final upright = img
            .bakeOrientation(img.decodeJpg(jpeg)!)
            .convert(numChannels: 3);
        for (final rotation in [0, 90, 180, 270]) {
          for (final mirror in [false, true]) {
            final expected = img.copyRotate(upright, angle: rotation);
            if (mirror) img.flipHorizontal(expected);
            final actual = cameraRgb(
              CameraFrame(
                width: 19,
                height: 13,
                format: FrameFormat.jpeg,
                rotation: rotation,
                mirrored: mirror,
                timestamp: Duration.zero,
                planes: [CameraPlane(jpeg, rowStride: 0, pixelStride: 0)],
              ),
            );
            expect(
              (actual.width, actual.height),
              (expected.width, expected.height),
            );
            expect(actual.getBytes(), expected.getBytes());
            expect(actual.exif.imageIfd.hasOrientation, isFalse);
          }
        }
      }
    },
  );

  test('16-bit PNG reference has a packed 8-bit RGB native input', () {
    final source = img.Image(
      width: 3,
      height: 1,
      format: img.Format.uint16,
      numChannels: 3,
    );
    source.setPixelRgb(0, 0, 0, 65535, 0);
    source.setPixelRgb(1, 0, 65535, 0, 65535);
    source.setPixelRgb(2, 0, 0x1234, 0x80fe, 0xfe01);
    final actual = decodeReference(img.encodePng(source));
    expect(actual.format, img.Format.uint8);
    expect(actual.getBytes(), [0, 255, 0, 255, 0, 255, 0x12, 0x80, 0xfe]);
  });

  for (final format in [img.Format.uint8, img.Format.uint16]) {
    test(
      'reference uses the same white matte for preview and inference ($format)',
      () {
        final source = img.Image(
          width: 3,
          height: 1,
          format: format,
          numChannels: 4,
        );
        final scale = format == img.Format.uint8 ? 1 : 257;
        for (var x = 0; x < 3; x++) {
          source.setPixelRgba(
            x,
            0,
            40 * scale,
            80 * scale,
            160 * scale,
            [0, 128, 255][x] * scale,
          );
        }
        final rgb = decodeReference(img.encodePng(source));
        expect(rgb.getBytes(), [255, 255, 255, 147, 167, 207, 40, 80, 160]);
        final preview = img.decodePng(encodeReferencePreview(rgb))!;
        expect(preview.hasAlpha, isFalse);
        expect(preview.getBytes(), rgb.getBytes());
      },
    );
  }

  test('grayscale alpha uses the second channel as opacity', () {
    final gray = img.Image(width: 1, height: 1, numChannels: 2);
    gray.toUint8List().setAll(0, [37, 128]);
    expect(decodeReference(img.encodePng(gray)).getBytes(), [146, 146, 146]);
  });

  test('indexed PNG uses palette opacity and color', () {
    final indexed = img.Image(
      width: 2,
      height: 1,
      format: img.Format.uint1,
      withPalette: true,
      numChannels: 4,
    );
    indexed.palette!.setRgba(0, 11, 22, 33, 0);
    indexed.palette!.setRgba(1, 40, 80, 160, 128);
    indexed.getPixel(1, 0).index = 1;
    expect(decodeReference(img.encodePng(indexed)).getBytes(), [
      255,
      255,
      255,
      147,
      167,
      207,
    ]);
  });
}
