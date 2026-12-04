"""Read a cropped license plate image with FAKMAT.

Usage:
    python examples/read_crop.py examples/samples/plate-34DMO101.jpg

The input must be an image that contains only the plate (a crop).
For full camera frames, use read_image.py, which finds the plates first.
"""

import argparse
from pathlib import Path

from fast_plate_ocr import LicensePlateRecognizer

MODELS = Path(__file__).resolve().parent.parent / "models"


def main() -> None:
    parser = argparse.ArgumentParser(description="Read cropped plate images with FAKMAT.")
    parser.add_argument("images", nargs="+", help="plate crop image file(s)")
    parser.add_argument("--model", default=str(MODELS / "fakmat-v1.2.onnx"))
    parser.add_argument("--config", default=str(MODELS / "fakmat-v1.2.yaml"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = parser.parse_args()

    reader = LicensePlateRecognizer(
        onnx_model_path=args.model,
        plate_config_path=args.config,
        device=args.device,
    )
    results = reader.run(args.images, return_confidence=True)
    for path, result in zip(args.images, results):
        lowest = float(result.char_probs.min()) if result.char_probs is not None else float("nan")
        print(f"{path}\t{result.plate}\tlowest char confidence {lowest:.3f}\tregion {result.region}")


if __name__ == "__main__":
    main()
