# 单帧人脸核验性能基准

从解压后的 SDK 根目录运行。Windows x64 包含原生推理 DLL、ncnn 运行库、五个模型、固定输入以及 0.1.0 的相机像素转换代码。复测环境使用 Flutter 3.47.7、Dart 3.13.5 和 Windows x64 的 Visual C++ 运行库。

```powershell
Copy-Item tool/benchmark/pubspec.lock pubspec.lock
flutter pub get --enforce-lockfile
flutter test --no-pub --reporter expanded tool/benchmark/camera_benchmark_test.dart
```

默认每种格式每个版本预热 6 次，采样 50 次。每对输入交换先后顺序。程序先核对输入的 SHA-256，在预热时逐项比对 RGB 像素摘要、人脸框、128 维特征、质量、活体分数和双眼开合比。模型未识别到单张合格人脸、结果不一致或依赖加载失败时，命令以失败状态退出。

每个格式和版本输出一行 JSON，包括样本数及图像预处理、原生推理、单帧往返的 P50、P95 毫秒数。往返从创建可转移的帧数据计时，到工作 isolate 回传结果为止。原生推理时间包含 FFI 调用。采集、参考照预处理、会话窗口、取照编码和 UI 显示均在计时范围之外。不同机器、负载和 Flutter 构建模式会影响延迟，具体百分比随实测变化。

可通过环境变量调整运行参数。PowerShell 例如：

```powershell
$env:FACE_BENCH_SAMPLES = '100'
$env:FACE_BENCH_LIBRARY = (Resolve-Path tool/benchmark/windows-x64/face_verification_sdk.dll).Path
flutter test --no-pub --reporter expanded tool/benchmark/camera_benchmark_test.dart
```

使用其他桌面平台时，准备与测试进程架构一致的 ncnn 20261020 开发包与 C++17 编译器，从源码构建主机推理库，并将 `FACE_BENCH_LIBRARY` 指向生成的共享库。共享 ncnn 及其运行时依赖需能被系统加载。在 Windows 上，基准也会查找与推理 DLL 同目录的 `ncnn.dll`。

```sh
cmake -S src -B build/bench-host -Dncnn_DIR="/path/to/ncnn/lib/cmake/ncnn" -DCMAKE_BUILD_TYPE=Release
cmake --build build/bench-host --config Release
```

## 输入生成与来源

固定输入由同一张照片制成。正立画面为 1280 × 720，BGRA 和 YUV420 保存为需要顺时针旋转 90° 的传感器方向，JPEG 保存为正立方向。普通基准运行直接读取随包字节。通过以下命令可在单独的目录重新生成五个输入并逐文件校验，已验证的生成环境为 Pillow 13.0.0 和 NumPy 2.5.5。

```sh
python -m pip install Pillow==13.0.0 numpy==2.5.5
python tool/benchmark/generate_inputs.py build/regenerated-frames
```

样图是 NASA 的 Eileen Collins 照片，取自 scikit-image 的公共领域数据集。它用于驱动完整推理路径，不提供活体准确率标签。[原图说明](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

主机 ncnn 运行库的许可见 [ncnn 许可](../../third_party/ncnn.txt)。基准目录位于 Flutter 资产清单之外。
