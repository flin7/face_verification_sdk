# 第三方组件和模型

| 组件 | 随包内容与来源 | 许可证 |
| --- | --- | --- |
| YuNet | OpenCV Zoo 2023mar 模型，ncnn 格式。人脸检测后处理参考 OpenCV FaceDetectorYN。 [模型和许可证](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) | [MIT](third_party/yunet.txt) |
| SFace | OpenCV Zoo 2021dec 模型，ncnn 格式。人脸对齐模板参考 OpenCV FaceRecognizerSF。 [模型和许可证](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface) | [Apache 2.0](third_party/sface.txt) |
| MiniFASNet | 小视科技在 Silent-Face-Anti-Spoofing 仓库发布的 V1SE 和 V2 检查点，ncnn 格式。 [仓库及其许可证](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/tree/b6d5f04ad78778917853b25c778acef6d5626d15) | [上游仓库 Apache 2.0](third_party/minifasnet.txt) |
| Face Mesh V2 | Google Face Landmarker float16/1 包中的面部关键点模型，ncnn 格式。 [模型卡](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf) | [Apache 2.0](third_party/face-mesh.txt) |
| ncnn | 腾讯 ncnn 20261020 CPU 静态库和头文件。 [发布页](https://github.com/Tencent/ncnn/releases/tag/20261020) | [BSD 3-Clause](third_party/ncnn.txt) |
| OpenMP | 来自 ncnn Apple 发布包的 OpenMP iOS 静态库。 [LLVM OpenMP](https://github.com/llvm/llvm-project/tree/main/openmp) | [Apache 2.0 with LLVM exceptions](third_party/openmp.txt) |
| Flutter 示例模板 | Flutter 和 Flutter OHOS 工具链的应用模板。 [Flutter](https://github.com/flutter/flutter) · [OHOS 适配](https://gitcode.com/openharmony-sig/flutter_flutter) | [BSD 3-Clause](third_party/flutter-templates.txt) |

模型转换与原始文件 SHA-256 记录在 `assets/models/manifest.json`。MiniFASNet 上游仓库附有代码与检查点的来源。上游资料中未找到单独的训练数据授权清单。

## 重建第三方文件

已交付的文件可以直接使用。如需重建，使用 Python 3.13 和下列版本。转换脚本在写入权重前，对比上游运行器与 ncnn 的输出。原生库脚本验证上游归档的 SHA-256。

```sh
python -m pip install pnnx==20261020 ncnn==1.0.20261020 numpy==2.5.5 onnx==1.23.2 onnxruntime==1.32.0 torch==2.15.0 tensorflow==2.21.0 tf2onnx==1.17.0
python tool/prepare_models.py --work ../model-work
python tool/prepare_native.py --archives ../native-downloads
```
