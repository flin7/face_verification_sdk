# Flutter 离线人脸核验 SDK

`face_verification_sdk` 接收 Flutter `camera` 的实时画面和调用方指定的 JPEG 或 PNG 参考照。在设备端执行 1:1 比对、静默活体检测和双眼开合检测。核验通过时返回参与判定的合格帧 JPEG。SDK 的照片、帧和人脸特征在内存中处理。

## 集成

将本目录放入应用工程可访问的位置，然后添加路径依赖。模型和移动端 ncnn 库已随源码交付。

```yaml
dependencies:
  face_verification_sdk:
    path: ../face_verification_sdk
  camera: 0.11.3
```

宿主应用持有 `CameraController`，负责前置摄像头预览、权限和前后台生命周期。一个 SDK 实例同一时间处理一个会话，可在会话结束后复用。下方示例假定 `controller` 已成功初始化，并传入与实际图像缓冲区相符的方向和镜像数据。

```dart
final sdk = await FaceVerificationSdk.initialize();
try {
  final session = await sdk.startSession(referenceJpegOrPngBytes, config);
  final listener = session.events.listen((event) {
    updateCaptureHint(event.frameStatus, event.liveness);
    updateEyes(event.leftEye, event.rightEye, event.bothEyesClosed);
  });
  final clock = Stopwatch()..start();
  try {
    await controller.startImageStream((image) {
      try {
        session.submitFrame(CameraFrame.fromCameraImage(
          image,
          rotation: clockwiseRotation,
          mirrored: imageBufferIsMirrored,
          timestamp: clock.elapsed,
        ));
      } on SdkException {
        session.cancel();
      }
    });
    final result = await session.result;
    if (result.outcome == VerificationOutcome.passed) {
      showVerifiedImage(result.jpegBytes!);
    }
  } finally {
    session.cancel();
    await listener.cancel();
    if (controller.value.isStreamingImages) {
      await controller.stopImageStream();
    }
  }
} finally {
  await sdk.dispose();
}
```

`config` 为 `VerificationConfig`，需要传入比对阈值、活体通过与疑似攻击阈值、闭眼与睁眼阈值。`example/lib/main.dart` 中的数值用于演示。正式接入时，用目标设备与采集条件的实测数据配置阈值。

`rotation` 表示解码后的缓冲区转成正立画面所需的顺时针角度。JPEG 自带的 EXIF 方向在解码时先处理。`mirrored` 表示正立后还需水平翻转。请以未叠加预览变换的实际帧为准。眼睛的左右以画面中人的左右为准。SDK 支持有行填充的 BGRA8888、三平面 YUV420、NV21、NV12 和单平面 JPEG。低质量、多人和证据不足会通过会话事件反馈。忙时或限流时，`submitFrame` 返回 `false`，可继续送下一帧。

参考照采用白色背景合成透明 PNG，16 位 PNG 先取各通道的高八位。需要显示参考照时，调用 `startSession(bytes, config, includeReferencePreview: true)`，用 `Image.memory(session.referencePreviewPng!)` 显示同一份推理输入生成的无损 PNG。预览编码在工作 isolate 内执行，默认关闭。

单帧基准的输入、历史实现和 Windows x64 推理库随源码包提供。运行方法见[性能基准说明](tool/benchmark/README.md)。

## 运行示例

从 `example` 目录运行。示例通过相册选择参考照，并在通过时显示来自图像流的 JPEG。

| 平台 | 工具链与接入 |
| --- | --- |
| Android | Android API 24+，compileSdk 36，NDK 30.0.16248370，CMake 3.22.1。示例工程基于 Flutter 3.47.7。接入时声明相机权限，运行 `flutter pub get` 和 `flutter run`。 |
| iOS | SDK Pod 和随附 ncnn 静态库以 iOS 13 为最低目标。示例使用 Flutter 3.47.7 的 iOS 15+ 工程模板。用 macOS、Xcode 和 CocoaPods 构建，设置签名并在宿主 Info.plist 声明相机及相册用途。运行 `flutter pub get` 和 `flutter run`。 |
| HarmonyOS | 使用 [Flutter OHOS 3.35.7](https://gitcode.com/CPF-Flutter/flutter_flutter/tree/oh-3.35.7-dev) 与 DevEco Studio。先将 `pubspec_overrides.ohos.yaml` 复制为 `pubspec_overrides.yaml`，再用鸿蒙 Flutter 运行 `flutter pub get`。在 DevEco Studio 为 `example/ohos` 配置签名，然后运行 `flutter run -d <device-id>`。示例工程最低目标为 HarmonyOS 5.0，签名前请在目标真机确认兼容性。 |

鸿蒙示例使用已固定版本的 camera 适配器和单平面 JPEG 图像流。插件输出的 JPEG 原始格式值为 2000。示例默认以正立、未镜像的缓冲区处理。若真机输出方向不同，可用 `--dart-define=OHOS_FRAME_ROTATION=90` 或 `--dart-define=OHOS_FRAME_MIRRORED=true` 校正。完成鸿蒙联调后切回 Android 或 iOS 前，请移开示例的 `pubspec_overrides.yaml`。

DevEco Studio 可能将本机签名配置写入共享的 `example/ohos/build-profile.json5`。提交前检查 `signingConfigs`，移除本机路径和签名凭据。

## 判定与结果

- YuNet 找到单人脸后，SFace 提取归一化特征，计算与参考照的余弦相似度。参考照仅用于 1:1 比对。
- 两个 MiniFASNet 模型使用同一视频帧的多尺度人脸区域，合并活体评分。连续有效帧至少五帧、时间跨度至少 400 毫秒，并且来自同一张脸。多脸、换脸、帧间断以及活体证据缺失会清空判定窗口。核验通过时，从当前窗口返回质量最高的合格帧。
- Face Mesh V2 提供眼睑关键点，SDK 独立返回左右眼的 `open`、`closed` 或 `unknown`。闭眼状态不影响核验与取照。强遮挡时，关键点模型可能仍输出估计位置，眼睛结果的可靠性要以目标条件实测为准。
- 会话结果包括 `passed`、`identityMismatch`、`suspectedAttack`、`insufficientEvidence`、`cancelled` 或 `error`。只有 `passed` 附带 JPEG。

本方案面向普通身份核验中的 RGB 展示攻击检测。实测前，打印照片、屏幕照片和视频回放的通过率均未知。摄像头流注入和高仿面具的防护能力需要专项验收。

模型来源、版本和 SHA-256 见 `assets/models/manifest.json`。许可证见 [THIRD_PARTY.md](THIRD_PARTY.md)，验证范围和待验收项见 [VERIFICATION.md](VERIFICATION.md)。
