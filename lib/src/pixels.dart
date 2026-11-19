import 'dart:typed_data';

import 'package:image/image.dart' as img;

import 'camera_frame.dart';
import 'types.dart';

const maximumPixels = 16 * 1024 * 1024;

img.Image decodeReference(Uint8List input) {
  if (input.isEmpty || input.length > 24 * 1024 * 1024) {
    throw const SdkException(
      SdkErrorCode.invalidReference,
      'Invalid reference image size.',
    );
  }
  try {
    final img.Decoder? decoder = img.JpegDecoder().isValidFile(input)
        ? img.JpegDecoder()
        : img.PngDecoder().isValidFile(input)
        ? img.PngDecoder()
        : null;
    final info = decoder?.startDecode(input);
    if (info == null ||
        info.width <= 0 ||
        info.height <= 0 ||
        info.width * info.height > maximumPixels) {
      throw const FormatException('Invalid dimensions or image format.');
    }
    final decoded = decoder!.decodeFrame(0);
    if (decoded == null)
      throw const FormatException('Cannot decode reference.');
    return img.bakeOrientation(decoded).convert(numChannels: 3);
  } catch (_) {
    throw const SdkException(
      SdkErrorCode.invalidReference,
      'Supply a decodable JPEG or PNG reference photo.',
    );
  }
}

void validateFrame(CameraFrame frame) {
  const invalid = SdkException(
    SdkErrorCode.invalidFrame,
    'Invalid camera frame or plane layout.',
  );
  final w = frame.width;
  final h = frame.height;
  if (w <= 0 ||
      h <= 0 ||
      w * h > maximumPixels ||
      frame.timestamp.isNegative ||
      !const [0, 90, 180, 270].contains(frame.rotation)) {
    throw invalid;
  }
  final cw = (w + 1) ~/ 2;
  final ch = (h + 1) ~/ 2;

  void plane(int index, int columns, int rows, int sampleBytes) {
    final p = frame.planes[index];
    final rowBytes = (columns - 1) * p.pixelStride + sampleBytes;
    if (p.pixelStride < sampleBytes ||
        p.rowStride < rowBytes ||
        p.bytes.lengthInBytes < (rows - 1) * p.rowStride + rowBytes) {
      throw invalid;
    }
  }

  switch (frame.format) {
    case FrameFormat.jpeg:
      if (frame.planes.length != 1 ||
          frame.planes.single.bytes.length < 4 ||
          frame.planes.single.bytes.length > 24 * 1024 * 1024) {
        throw invalid;
      }
    case FrameFormat.bgra8888:
      if (frame.planes.length != 1) throw invalid;
      plane(0, w, h, 4);
    case FrameFormat.yuv420:
      if (frame.planes.length != 3) throw invalid;
      plane(0, w, h, 1);
      plane(1, cw, ch, 1);
      plane(2, cw, ch, 1);
    case FrameFormat.nv12:
    case FrameFormat.nv21:
      if (frame.planes.length == 2) {
        plane(0, w, h, 1);
        plane(1, cw, ch, 2);
      } else if (frame.planes.length == 1) {
        final p = frame.planes.single;
        if (p.pixelStride != 1 ||
            p.rowStride < 2 * cw ||
            p.bytes.lengthInBytes < p.rowStride * (h + ch - 1) + 2 * cw) {
          throw invalid;
        }
      } else {
        throw invalid;
      }
  }
}

img.Image cameraRgb(CameraFrame frame) {
  validateFrame(frame);
  if (frame.format == FrameFormat.jpeg) {
    final decoder = img.JpegDecoder();
    try {
      final info = decoder.startDecode(frame.planes.single.bytes);
      if (info == null || info.width * info.height > maximumPixels) {
        throw const FormatException();
      }
      var decoded = img
          .bakeOrientation(decoder.decodeFrame(0)!)
          .convert(numChannels: 3);
      decoded.exif.clear();
      if (frame.rotation != 0) {
        decoded = img.copyRotate(decoded, angle: frame.rotation);
      }
      return frame.mirrored ? img.flipHorizontal(decoded) : decoded;
    } catch (_) {
      throw const SdkException(
        SdkErrorCode.invalidFrame,
        'Invalid camera JPEG.',
      );
    }
  }
  final w = frame.width;
  final h = frame.height;
  final rotated = frame.rotation == 90 || frame.rotation == 270;
  final outWidth = rotated ? h : w;
  final outHeight = rotated ? w : h;
  final rgb = Uint8List(outWidth * outHeight * 3);
  final p0 = frame.planes[0];
  final p1 = frame.planes.length >= 2 ? frame.planes[1] : p0;
  final p2 = frame.planes.length == 3 ? frame.planes[2] : p1;
  final packedChroma = frame.planes.length == 1;
  final isNv21 = frame.format == FrameFormat.nv21;
  final yuv420 = frame.format == FrameFormat.yuv420;

  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final (rx, ry) = switch (frame.rotation) {
        90 => (h - 1 - y, x),
        180 => (w - 1 - x, h - 1 - y),
        270 => (y, w - 1 - x),
        _ => (x, y),
      };
      final offset =
          (ry * outWidth + (frame.mirrored ? outWidth - 1 - rx : rx)) * 3;
      final yIndex = y * p0.rowStride + x * p0.pixelStride;
      if (frame.format == FrameFormat.bgra8888) {
        rgb[offset] = p0.bytes[yIndex + 2];
        rgb[offset + 1] = p0.bytes[yIndex + 1];
        rgb[offset + 2] = p0.bytes[yIndex];
        continue;
      }
      final cx = x ~/ 2;
      final cy = y ~/ 2;
      final chroma =
          cy * p1.rowStride +
          (packedChroma ? h * p0.rowStride + 2 * cx : cx * p1.pixelStride);
      final u = p1.bytes[chroma + (isNv21 ? 1 : 0)] - 128;
      final v =
          (yuv420
              ? p2.bytes[cy * p2.rowStride + cx * p2.pixelStride]
              : p1.bytes[chroma + (isNv21 ? 0 : 1)]) -
          128;
      final luma = 298 * (p0.bytes[yIndex] - 16).clamp(0, 255);
      rgb[offset] = ((luma + 409 * v + 128) >> 8).clamp(0, 255);
      rgb[offset + 1] = ((luma - 100 * u - 208 * v + 128) >> 8).clamp(0, 255);
      rgb[offset + 2] = ((luma + 516 * u + 128) >> 8).clamp(0, 255);
    }
  }
  return img.Image.fromBytes(
    width: outWidth,
    height: outHeight,
    bytes: rgb.buffer,
    numChannels: 3,
    order: img.ChannelOrder.rgb,
  );
}
