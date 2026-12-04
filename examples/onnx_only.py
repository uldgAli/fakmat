"""Run FAKMAT with ONNX Runtime only (no fast-plate-ocr dependency).

Usage:
    python examples/onnx_only.py examples/samples/plate-34DMO101.jpg

Useful when you want to embed the model in your own pipeline or port it to
another language. Everything the model needs is shown here.

Model contract
    input  "input"  uint8 [batch, 64, 128, 3]  RGB, resized to 128x64 (no aspect-ratio padding)
    output "plate"  float [batch, 10, 37]      per-slot probabilities over ALPHABET
    output "region" float [batch, 66]          country probabilities (see models/fakmat-v1.2.yaml)
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml

MODELS = Path(__file__).resolve().parent.parent / "models"


def load(model_path: Path, config_path: Path):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return session, config


def preprocess(path: str, config: dict) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"cannot read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (config["img_width"], config["img_height"]), interpolation=cv2.INTER_LINEAR)
    return image[np.newaxis].astype(np.uint8)


def decode(plate_probs: np.ndarray, config: dict):
    alphabet = config["alphabet"]
    pad = config["pad_char"]
    best = plate_probs.argmax(axis=-1)
    confidence = plate_probs.max(axis=-1)
    text = "".join(alphabet[i] for i in best).rstrip(pad)
    return text, confidence[: len(text)]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    session, config = load(MODELS / "fakmat-v1.2.onnx", MODELS / "fakmat-v1.2.yaml")
    for path in sys.argv[1:]:
        plate_probs, region_probs = session.run(["plate", "region"], {"input": preprocess(path, config)})
        text, confidence = decode(plate_probs[0], config)
        region = config["plate_regions"][int(region_probs[0].argmax())]
        print(f"{path}\t{text}\tlowest char confidence {confidence.min():.3f}\tregion {region}")


if __name__ == "__main__":
    main()
