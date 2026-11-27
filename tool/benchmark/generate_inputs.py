"""Regenerate the 720p benchmark fixtures from the included scikit-image astronaut."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for regenerated inputs")
    destination = parser.parse_args().output
    destination.mkdir(parents=True, exist_ok=True)
    with Image.open(FIXTURES / "astronaut.png") as source:
        portrait = source.convert("RGB").resize((720, 720), Image.Resampling.BICUBIC)
    rgb = Image.new("RGB", (1280, 720), (80, 80, 80))
    rgb.paste(portrait, (280, 0))
    rgb.save(destination / "frame.jpg", quality=90)
    sensor = np.array(rgb.transpose(Image.Transpose.ROTATE_90))
    height, width, _ = sensor.shape
    bgra = np.empty((height, width, 4), np.uint8)
    bgra[:, :, :3] = sensor[:, :, ::-1]
    bgra[:, :, 3] = 255
    (destination / "frame.bgra").write_bytes(bgra.tobytes())
    red, green, blue = np.moveaxis(sensor.astype(float), 2, 0)
    luma = np.rint(.257 * red + .504 * green + .098 * blue + 16).astype(np.uint8)
    (destination / "frame.y").write_bytes(luma.tobytes())
    for filename, chroma in (
        ("frame.u", -.148 * red - .291 * green + .439 * blue + 128),
        ("frame.v", .439 * red - .368 * green - .071 * blue + 128),
    ):
        subsampled = chroma.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))
        (destination / filename).write_bytes(subsampled.round().astype(np.uint8).tobytes())
    for name, expected in json.loads((FIXTURES / "sha256.json").read_text()).items():
        digest = hashlib.sha256((destination / name).read_bytes()).hexdigest()
        if digest != expected:
            raise SystemExit(f"{name} SHA-256 mismatch: {digest}")
    print("All five generated inputs match the packaged fixtures.")


if __name__ == "__main__":
    main()
