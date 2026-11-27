import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:face_verification_sdk/face_verification_sdk.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  runApp(
    const MaterialApp(
      debugShowCheckedModeBanner: false,
      home: VerificationDemo(),
    ),
  );
}

class VerificationDemo extends StatefulWidget {
  const VerificationDemo({super.key});

  @override
  State<VerificationDemo> createState() => _VerificationDemoState();
}

class _VerificationDemoState extends State<VerificationDemo>
    with WidgetsBindingObserver {
  static const _ohosRotation = int.fromEnvironment('OHOS_FRAME_ROTATION');
  static const _ohosMirrored = bool.fromEnvironment('OHOS_FRAME_MIRRORED');
  final _picker = ImagePicker();
  FaceVerificationSdk? _sdk;
  CameraController? _camera;
  FaceVerificationSession? _session;
  VerificationEvent? _event;
  VerificationResult? _result;
  Uint8List? _referencePreview;
  String? _error;
  bool _running = false;
  bool _interrupted = false;

  bool get _isOhos => Platform.operatingSystem == 'ohos';

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    // The system photo picker itself can temporarily make the app inactive.
    if (_camera != null && state != AppLifecycleState.resumed) {
      _interrupted = true;
      _session?.cancel();
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _interrupted = true;
    _session?.cancel();
    unawaited(_sdk?.dispose());
    super.dispose();
  }

  Future<void> _verify() async {
    if (_running) return;
    setState(() {
      _running = true;
      _interrupted = false;
      _event = null;
      _result = null;
      _referencePreview = null;
      _error = null;
    });

    CameraController? camera;
    FaceVerificationSession? session;
    StreamSubscription<VerificationEvent>? events;
    try {
      final reference = await _picker.pickImage(source: ImageSource.gallery);
      if (reference == null || !mounted) return;
      if (await reference.length() > 24 * 1024 * 1024) {
        throw const FormatException('请选择 24 MB 以内的 JPEG 或 PNG。');
      }
      final sdk = _sdk ?? await FaceVerificationSdk.initialize();
      if (!mounted) {
        await sdk.dispose();
        return;
      }
      _sdk = sdk;
      final cameras = await availableCameras();
      if (!mounted) return;
      final front = cameras.firstWhere(
        (entry) => entry.lensDirection == CameraLensDirection.front,
        orElse: () => throw StateError('没有可用的前置摄像头。'),
      );
      camera = CameraController(
        front,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: _isOhos
            ? ImageFormatGroup.jpeg
            : Platform.isIOS
            ? ImageFormatGroup.bgra8888
            : ImageFormatGroup.yuv420,
      );
      _camera = camera;
      await camera.initialize();
      if (!mounted || _interrupted) return;
      await camera.lockCaptureOrientation(DeviceOrientation.portraitUp);
      if (!mounted || _interrupted) return;
      setState(() {});
      session = await sdk.startSession(
        await reference.readAsBytes(),
        // Demo values only. Calibrate before production use.
        VerificationConfig(
          matchThreshold: 0.45,
          liveThreshold: 0.80,
          attackThreshold: 0.25,
          eyeClosedRatio: 0.15,
          eyeOpenRatio: 0.21,
        ),
        includeReferencePreview: true,
      );
      _session = session;
      if (!mounted || _interrupted) return;
      setState(() => _referencePreview = session!.referencePreviewPng);
      events = session.events.listen((event) {
        if (mounted) setState(() => _event = event);
      });
      final clock = Stopwatch()..start();
      final rotation = _isOhos
          ? _ohosRotation
          : Platform.isIOS
          ? 0
          : front.sensorOrientation;
      final mirrored = _isOhos ? _ohosMirrored : Platform.isIOS;
      await camera.startImageStream((frame) {
        if (_interrupted || !mounted) return;
        try {
          session!.submitFrame(
            CameraFrame.fromCameraImage(
              frame,
              rotation: rotation,
              mirrored: mirrored,
              timestamp: clock.elapsed,
              format: _isOhos ? FrameFormat.jpeg : null,
            ),
          );
        } on SdkException catch (error) {
          setState(() => _error = error.message);
          session!.cancel();
        }
      });
      final result = await session.result;
      if (mounted) setState(() => _result = result);
    } catch (error) {
      if (mounted) setState(() => _error = error.toString());
    } finally {
      session?.cancel();
      _session = null;
      await events?.cancel();
      if (camera != null) {
        try {
          try {
            if (camera.value.isStreamingImages) await camera.stopImageStream();
          } finally {
            await camera.dispose();
          }
        } catch (error) {
          if (mounted) setState(() => _error ??= error.toString());
        }
      }
      _camera = null;
      if (mounted) setState(() => _running = false);
    }
  }

  String _eye(EyeState? state) => switch (state) {
    EyeState.open => '睁开',
    EyeState.closed => '闭合',
    _ => '未知',
  };

  @override
  Widget build(BuildContext context) {
    final camera = _camera;
    final result = _result;
    final jpeg = result?.jpegBytes;
    final event = result?.evidence ?? _event;
    final frameHint = switch (event?.frameStatus) {
      FrameStatus.noFace => '请将脸移到画面中',
      FrameStatus.multipleFaces => '请保持画面中只有一人',
      FrameStatus.lowQuality => '请正视镜头，靠近一些并确保光线充足',
      FrameStatus.accepted => '正在核验',
      null => '请选择一张参考照片',
    };
    final status = switch (result?.outcome) {
      VerificationOutcome.passed => '核验通过',
      VerificationOutcome.identityMismatch => '与参考照片不匹配',
      VerificationOutcome.suspectedAttack => '疑似展示攻击',
      VerificationOutcome.insufficientEvidence => '证据不足，请重试',
      VerificationOutcome.cancelled => '核验已取消',
      VerificationOutcome.error => result?.error?.message ?? '核验失败',
      null => frameHint,
    };
    return Scaffold(
      appBar: AppBar(title: const Text('离线人脸核验')),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(20),
          children: [
            if (_referencePreview case final preview?)
              ListTile(
                leading: Image.memory(preview, width: 56, fit: BoxFit.contain),
                title: const Text('核验使用的参考照'),
              ),
            if (_running && camera?.value.isInitialized == true)
              ClipRRect(
                borderRadius: BorderRadius.circular(10),
                child: CameraPreview(camera!),
              )
            else if (jpeg != null)
              Image.memory(jpeg),
            const SizedBox(height: 14),
            Text(
              _error ?? status,
              style: Theme.of(context).textTheme.titleMedium,
            ),
            if (event != null)
              Text('左眼 ${_eye(event.leftEye)}  ·  右眼 ${_eye(event.rightEye)}'),
            const SizedBox(height: 12),
            FilledButton(
              onPressed: _running ? null : _verify,
              child: const Text('选择参考照片并核验'),
            ),
            if (_session != null && result == null)
              TextButton(
                onPressed: () => _session?.cancel(),
                child: const Text('取消核验'),
              ),
          ],
        ),
      ),
    );
  }
}
