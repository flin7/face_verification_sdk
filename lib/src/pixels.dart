import 'dart:typed_data';

import 'package:image/image.dart' as img;

import 'camera_frame.dart';
import 'types.dart';

const maximumPixels = 16 * 1024 * 1024;

img.Image _uprightRgb8(img.Image decoded) {
  final orientation = decoded.exif.imageIfd.orientation;
  final upright = orientation == null || orientation == 1
      ? decoded
      : img.bakeOrientation(decoded);
  if (upright.format == img.Format.uint8 &&
      upright.numChannels == 3 &&
      !upright.hasPalette) {
    return upright;
  }
  if (upright.hasAlpha) {
    final rgb = img.Image(width: upright.width, height: upright.height);
    final bytes = rgb.toUint8List();
    final grayscale = upright.numChannels == 2;
    // PNG palette entries carry 8-bit colors even when indices use fewer bits.
    final shift = !upright.hasPalette && upright.format == img.Format.uint16
        ? 8
        : 0;
    var offset = 0;
    for (final p in upright) {
      final alpha = p[grayscale ? 1 : 3].toInt() >> shift;
      for (var c = 0; c < 3; c++) {
        final color = p[grayscale ? 0 : c].toInt() >> shift;
        bytes[offset++] = (color * alpha + 255 * (255 - alpha) + 127) ~/ 255;
      }
    }
    return rgb;
  }
  return upright.convert(format: img.Format.uint8, numChannels: 3);
}

// Discard source color profiles and metadata before the UI decodes the preview.
Uint8List encodeReferencePreview(img.Image rgb) => img.encodePng(
  img.Image.fromBytes(
    width: rgb.width,
    height: rgb.height,
    bytes: rgb.toUint8List().buffer,
    numChannels: 3,
  ),
  level: 1,
);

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
    return _uprightRgb8(decoded);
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
      var decoded = _uprightRgb8(decoder.decodeFrame(0)!);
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
  final output = img.Image(width: outWidth, height: outHeight, numChannels: 3);
  final rgb = output.toUint8List();
  final lastColumn = (outWidth - 1) * 3;
  final firstX = frame.mirrored ? lastColumn : 0;
  final lastX = lastColumn - firstX;
  final right = frame.mirrored ? -3 : 3;
  final down = outWidth * 3;
  final lastRow = (outHeight - 1) * down;
  // Destination offset for source (0, 0), then the steps for source x and y.
  final (origin, stepX, stepY) = switch (frame.rotation) {
    90 => (lastX, down, -right),
    180 => (lastRow + lastX, -right, -down),
    270 => (lastRow + firstX, -down, right),
    _ => (firstX, right, down),
  };
  final first = frame.planes.first;
  final input = first.bytes;
  if (frame.format == FrameFormat.bgra8888) {
    for (var y = 0; y < h; y++) {
      var src = y * first.rowStride;
      var dst = origin + y * stepY;
      for (var x = 0; x < w; x++) {
        rgb[dst] = input[src + 2];
        rgb[dst + 1] = input[src + 1];
        rgb[dst + 2] = input[src];
        src += first.pixelStride;
        dst += stepX;
      }
    }
    return output;
  }

  final packed = frame.planes.length == 1;
  final planar = frame.format == FrameFormat.yuv420;
  final vu = frame.format == FrameFormat.nv21;
  final uPlane = packed ? first : frame.planes[1];
  final vPlane = planar ? frame.planes[2] : uPlane;
  final chromaStart = packed ? h * first.rowStride : 0;
  final uStart = chromaStart + (vu ? 1 : 0);
  final vStart = chromaStart + (planar || vu ? 0 : 1);
  final uStep = packed ? 2 : uPlane.pixelStride;
  final vStep = packed ? 2 : vPlane.pixelStride;
  for (var y = 0; y < h; y++) {
    var src = y * first.rowStride;
    var dst = origin + y * stepY;
    var ui = uStart + (y ~/ 2) * uPlane.rowStride;
    var vi = vStart + (y ~/ 2) * vPlane.rowStride;
    for (var x = 0; x < w; x += 2) {
      final u = uPlane.bytes[ui] - 128;
      final v = vPlane.bytes[vi] - 128;
      final red = 409 * v + 128;
      final green = 128 - 100 * u - 208 * v;
      final blue = 516 * u + 128;
      _writeRgb(rgb, dst, input[src], red, green, blue);
      if (x + 1 < w) {
        _writeRgb(
          rgb,
          dst + stepX,
          input[src + first.pixelStride],
          red,
          green,
          blue,
        );
      }
      src += 2 * first.pixelStride;
      dst += 2 * stepX;
      ui += uStep;
      vi += vStep;
    }
  }
  return output;
}

void _writeRgb(Uint8List rgb, int dst, int y, int red, int green, int blue) {
  final luma = 298 * (y - 16).clamp(0, 255);
  rgb[dst] = ((luma + red) >> 8).clamp(0, 255);
  rgb[dst + 1] = ((luma + green) >> 8).clamp(0, 255);
  rgb[dst + 2] = ((luma + blue) >> 8).clamp(0, 255);
}
