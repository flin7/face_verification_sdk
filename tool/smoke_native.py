"""Check the compiled C ABI and bundled models using a local face fixture."""
import argparse
import ctypes as c
import math
import os
from pathlib import Path

from PIL import Image

MODELS = Path(__file__).resolve().parents[1] / 'assets' / 'models'


class Observation(c.Structure):
    _fields_ = [
        ('faces', c.c_int32), ('usable', c.c_int32),
        ('quality', c.c_float), ('live_score', c.c_float),
        ('left_ratio', c.c_float), ('right_ratio', c.c_float),
        ('box', c.c_float * 4), ('embedding', c.c_float * 128),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('fixture', type=Path, help='Clear, frontal, single-face photograph.')
    args = parser.parse_args()
    library = args.library.resolve()
    loader = os.add_dll_directory(str(library.parent)) if os.name == 'nt' else None
    lib = c.CDLL(str(library))
    lib.fv_create.restype = c.c_void_p
    lib.fv_destroy.argtypes = [c.c_void_p]
    lib.fv_load.argtypes = [c.c_void_p, c.c_int32, c.c_char_p, c.c_uint32, c.c_char_p, c.c_uint32]
    lib.fv_analyze.argtypes = [c.c_void_p, c.c_char_p, c.c_int32, c.c_int32, c.c_int32, c.POINTER(Observation)]
    assert lib.fv_abi_version() == 1
    engine = lib.fv_create()
    assert engine
    try:
        for index, model in enumerate(('yunet', 'sface', 'fas1', 'fas2', 'mesh')):
            params = (MODELS / (model + '.param')).read_bytes()
            weights = (MODELS / (model + '.bin')).read_bytes()
            assert lib.fv_load(engine, index, params, len(params), weights, len(weights)) == 0, model

        def analyze(image, reference):
            sample = Observation()
            code = lib.fv_analyze(engine, image.tobytes(), image.width, image.height, reference, c.byref(sample))
            assert code == 0, (code, sample.faces, sample.usable)
            return sample

        assert analyze(Image.new('RGB', (320, 320)), 0).faces == 0
        with Image.open(args.fixture) as image:
            rgb = image.convert('RGB')
            reference = analyze(rgb, 1)
            sample = analyze(rgb, 0)
        assert reference.faces == 1 and reference.usable
        assert sample.faces == 1 and sample.usable
        dot = sum(a * b for a, b in zip(reference.embedding, sample.embedding))
        assert abs(dot - 1) < 0.001
        assert 0 <= sample.live_score <= 1
        assert math.isfinite(sample.left_ratio) and math.isfinite(sample.right_ratio)
        print('Native smoke passed: blank frame, normalized feature, PAD output and both eye ratios.')
        print(f'Fixture diagnostics: cosine={dot:.4f}, PAD={sample.live_score:.3f}, '
              f'eye ratios={sample.left_ratio:.3f}/{sample.right_ratio:.3f}')
    finally:
        lib.fv_destroy(engine)
        if loader is not None:
            loader.close()


if __name__ == '__main__':
    main()
