"""Convert pinned upstream models into the SDK bundle and check numerical parity."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile

import ncnn
import numpy as np
import onnx
import onnxruntime as ort
import pnnx

ZOO = '48b10fa505aeb51fbd127fc60a5c660040e823b7'
FAS = 'b6d5f04ad78778917853b25c778acef6d5626d15'
ZOO_ROOT = f'https://media.githubusercontent.com/media/opencv/opencv_zoo/{ZOO}/models'
FAS_ROOT = f'https://raw.githubusercontent.com/minivision-ai/Silent-Face-Anti-Spoofing/{FAS}'
SOURCES = {
    'yunet.onnx': f'{ZOO_ROOT}/face_detection_yunet/face_detection_yunet_2023mar.onnx',
    'sface.onnx': f'{ZOO_ROOT}/face_recognition_sface/face_recognition_sface_2021dec.onnx',
    'fas1.pth': f'{FAS_ROOT}/resources/anti_spoof_models/4_0_0_80x80_MiniFASNetV1SE.pth',
    'fas2.pth': f'{FAS_ROOT}/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth',
    'MiniFASNet.py': f'{FAS_ROOT}/src/model_lib/MiniFASNet.py',
    'face_landmarker.task': 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
}
INPUT_HASHES = {
    'yunet.onnx': '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4',
    'sface.onnx': '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79',
    'fas1.pth': '84ee1d37d96894d5e82de5a57df044ef80a58be2b218b5ed7cdfd875ec2f5990',
    'fas2.pth': 'a5eb02e1843f19b5386b953cc4c9f011c3f985d0ee2bb9819eea9a142099bec0',
    'MiniFASNet.py': 'e498c4ec5e1ddfaba62b941a126c19d65aa564999f3309661fe43ee8bf38acd7',
    'face_landmarker.task': '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff',
}
TARGET = Path(__file__).resolve().parents[1] / 'assets' / 'models'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(work, names):
    for name in names:
        destination = work / name
        if not destination.is_file():
            temporary = destination.with_suffix(destination.suffix + '.download')
            urllib.request.urlretrieve(SOURCES[name], temporary)
            temporary.replace(destination)
        if digest(destination) != INPUT_HASHES[name]:
            raise ValueError(f'Unexpected upstream checksum for {destination}')


def convert_pnnx(source, shape):
    binary = Path(pnnx.__file__).parent / ('pnnx.exe' if os.name == 'nt' else 'pnnx')
    log_file = source.with_suffix('.pnnx.log')
    with log_file.open('w', encoding='utf-8') as stream:
        completed = subprocess.run(
            [str(binary), source.name, 'inputshape=[' + ','.join(map(str, shape)) + ']', 'fp16=0'],
            cwd=source.parent, stdout=stream, stderr=subprocess.STDOUT,
        )
    if completed.returncode:
        raise RuntimeError(f'pnnx failed; see {log_file}')
    return source.with_suffix('.ncnn.param'), source.with_suffix('.ncnn.bin')


def ort_runner(path):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    key = session.get_inputs()[0].name
    names = [item.name for item in session.get_outputs()]
    return names, lambda data: session.run(None, {key: data})


def model_spec(work, name):
    if name in ('yunet', 'sface'):
        fetch(work, [name + '.onnx'])
        model = onnx.load(work / (name + '.onnx'))
        weights = {value.name for value in model.graph.initializer}
        for node in list(model.graph.input):
            if node.name in weights:
                model.graph.input.remove(node)
        size = 320 if name == 'yunet' else 112
        shape = [1, 3, size, size]
        if name == 'yunet':
            for dim, value in zip(model.graph.input[0].type.tensor_type.shape.dim, shape):
                dim.dim_value = value
            for out in model.graph.output:
                stride = int(out.name.split('_')[-1])
                out.type.tensor_type.shape.dim[1].dim_value = (size // stride) ** 2
        path = work / (name + '_fixed.onnx')
        onnx.save(model, path)
        outputs, runner = ort_runner(path)
        return path, shape, 255, outputs if name == 'yunet' else ['embedding'], runner
    if name in ('fas1', 'fas2'):
        fetch(work, [name + '.pth', 'MiniFASNet.py'])
        import torch
        sys.path.insert(0, str(work))
        try:
            from MiniFASNet import MiniFASNetV1SE, MiniFASNetV2
        finally:
            sys.path.pop(0)
        torch.set_num_threads(2)
        model = (MiniFASNetV1SE if name == 'fas1' else MiniFASNetV2)(conv6_kernel=(5, 5)).eval()
        state = torch.load(work / (name + '.pth'), map_location='cpu', weights_only=True)
        model.load_state_dict({key.removeprefix('module.'): value for key, value in state.items()})
        shape = [1, 3, 80, 80]
        path = work / (name + '.pt')
        torch.jit.trace(model, torch.zeros(shape)).save(str(path))

        def run(data):
            with torch.inference_mode():
                return [model(torch.from_numpy(data)).numpy()]
        return path, shape, 255, ['logits'], run

    fetch(work, ['face_landmarker.task'])
    path = work / 'mesh.tflite'
    with zipfile.ZipFile(work / 'face_landmarker.task') as task:
        path.write_bytes(task.read('face_landmarks_detector.tflite'))
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=2)
    interpreter.allocate_tensors()
    source_input, = interpreter.get_input_details()
    mesh_outputs = interpreter.get_output_details()
    converted = work / 'mesh.onnx'
    subprocess.run(
        [sys.executable, '-m', 'tf2onnx.convert', '--tflite', str(path),
         '--opset', '13', '--inputs-as-nchw', source_input['name'], '--output', str(converted)],
        check=True,
    )
    # Name the landmarks and face-presence flag from the TFLite signature.
    point_index = next(index for index, out in enumerate(mesh_outputs) if np.prod(out['shape']) == 1434)
    presence_index = next(index for index, out in enumerate(mesh_outputs) if out['name'] == 'Identity_1')
    names = [f'aux_{index}' for index in range(len(mesh_outputs))]
    names[point_index] = 'landmarks'
    names[presence_index] = 'presence'

    def run(data):
        interpreter.set_tensor(source_input['index'], np.ascontiguousarray(data.transpose(0, 2, 3, 1)))
        interpreter.invoke()
        return [interpreter.get_tensor(out['index']) for out in mesh_outputs]

    return converted, [1, 3, 256, 256], 1, names, run


def lower_mesh_padding(source, param_path):
    # PNNX leaves the pinned mesh graph's channel-only ONNX Pad nodes unlowered.
    # ncnn Padding parameter 8 pads the back of the outer (channel) dimension.
    graph = onnx.load(source).graph
    constants = {tensor.name: onnx.numpy_helper.to_array(tensor) for tensor in graph.initializer}
    widths = []
    for node in graph.node:
        if node.op_type == 'Pad':
            if len(node.input) != 2:
                raise ValueError('Unexpected mesh Pad inputs')
            pads = constants[node.input[1]].tolist()
            if len(pads) != 8 or any(pads[:5] + pads[6:]) or pads[5] <= 0:
                raise ValueError('Expected zero-padding on the back of the channel dimension')
            widths.append(pads[5])
    lines = param_path.read_text(encoding='utf-8').splitlines()
    pad_lines = [index for index, line in enumerate(lines) if line.startswith('Pad ')]
    if not pad_lines:
        return
    if len(pad_lines) != len(widths):
        raise ValueError('Unexpected mesh Pad node count')
    for index, width in zip(pad_lines, widths):
        fields = lines[index].split()
        if fields[2:4] != ['1', '1'] or len(fields) != 6:
            raise ValueError('Unexpected ncnn Pad node layout')
        fields[0] = 'Padding'
        lines[index] = ' '.join(fields + [f'8={width}'])
    param_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def convert(work, name):
    source, shape, scale, semantic_names, upstream = model_spec(work, name)
    param_path, bin_path = convert_pnnx(source, shape)
    if name == 'mesh':
        lower_mesh_padding(source, param_path)
    net = ncnn.Net()
    net.opt.num_threads = 2
    net.opt.use_packing_layout = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_arithmetic = False
    if net.load_param(str(param_path)) or net.load_model(str(bin_path)):
        raise RuntimeError(f'ncnn failed to load {name}')
    input_name, = net.input_names()
    output_names = net.output_names()
    matches = {index: set(output_names) for index in range(len(semantic_names))}
    rng = np.random.default_rng(831)
    for sample_index in range(3):
        sample = rng.random(shape, dtype=np.float32) * scale
        if sample_index == 1:
            sample = sample * 0.2 + scale * 0.4
        expected = [np.asarray(item).reshape(-1) for item in upstream(sample)]
        ex = net.create_extractor()
        if ex.input(input_name, ncnn.Mat(sample[0]).clone()):
            raise RuntimeError(f'Could not provide input to {name}')
        for output in output_names:
            code, array = ex.extract(output)
            if code:
                raise RuntimeError(f'Could not extract {name}/{output}')
            actual = np.array(array).reshape(-1)
            for index, reference in enumerate(expected):
                if actual.shape != reference.shape or not np.allclose(
                    actual, reference, rtol=0.003, atol=0.003,
                ):
                    matches[index].discard(output)
    if any(len(candidates) != 1 for candidates in matches.values()):
        raise RuntimeError(f'Output parity check failed for {name}: {matches}')
    rename = {input_name: 'input'}
    for index, semantic in enumerate(semantic_names):
        rename[next(iter(matches[index]))] = semantic
    graph = param_path.read_text(encoding='utf-8').splitlines()
    normalized = graph[:2]
    for line in graph[2:]:
        fields = line.split()
        end = 4 + int(fields[2]) + int(fields[3])
        fields[4:end] = [rename.get(token, token) for token in fields[4:end]]
        normalized.append(' '.join(fields))
    (TARGET / (name + '.param')).write_bytes(('\n'.join(normalized) + '\n').encode('utf-8'))
    shutil.copyfile(bin_path, TARGET / (name + '.bin'))
    print(f'{name}: parity passed ({len(semantic_names)} outputs)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True, help='Intermediate downloads and conversions.')
    parser.add_argument('--models', nargs='+', choices=['yunet', 'sface', 'fas1', 'fas2', 'mesh'],
                        default=['yunet', 'sface', 'fas1', 'fas2', 'mesh'])
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        convert(work, name)
    outputs = [TARGET / f'{name}.{ext}' for name in ['yunet', 'sface', 'fas1', 'fas2', 'mesh']
               for ext in ['param', 'bin']]
    if all(file.is_file() for file in outputs):
        manifest = {
            'format': 1,
            'sha256': {file.name: digest(file) for file in outputs},
            'upstream': {name: {'url': url, 'sha256': digest(work / name)}
                         for name, url in SOURCES.items() if (work / name).is_file()},
        }
        (TARGET / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
