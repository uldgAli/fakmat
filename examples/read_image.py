"""Find and read every license plate in a full camera frame.

Usage:
    python examples/read_image.py examples/samples/scene-34DMO101.jpg

Step 1: an open-source plate detector (open-image-models, MIT) finds the plates.
Step 2: each plate is cropped and read by FAKMAT.
Step 3: the reading is checked against the Turkish plate format.

The detector weights are downloaded automatically on first run.
"""

import argparse
import re
from pathlib import Path

import cv2
from fast_plate_ocr import LicensePlateRecognizer
from open_image_models import create_detector

MODELS = Path(__file__).resolve().parent.parent / "models"

# Turkish plates: province code 01-81, then 1-3 letters, then digits.
TURKISH_PLATE = re.compile(r"^(0[1-9]|[1-7]\d|8[01])([A-Z]\d{4,5}|[A-Z]{2}\d{3,4}|[A-Z]{3}\d{2,3})$")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and read plates in full images with FAKMAT.")
    parser.add_argument("image", help="camera frame (jpg/png)")
    parser.add_argument("--model", default=str(MODELS / "fakmat-v1.2.onnx"))
    parser.add_argument("--config", default=str(MODELS / "fakmat-v1.2.yaml"))
    parser.add_argument("--min-width", type=int, default=40, help="ignore plates narrower than this (px)")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"cannot read image: {args.image}")

    detector = create_detector("yolo-v9-t-640-license-plate-end2end", providers=["CPUExecutionProvider"])
    reader = LicensePlateRecognizer(onnx_model_path=args.model, plate_config_path=args.config, device="cpu")

    detections = detector.predict(frame)
    if not detections:
        print("no plate found")
        return

    for det in detections:
        box = det.bounding_box
        x1, y1, x2, y2 = max(0, box.x1), max(0, box.y1), box.x2, box.y2
        if x2 - x1 < args.min_width:
            continue
        crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        result = reader.run(crop, return_confidence=True)[0]
        valid = "valid" if TURKISH_PLATE.match(result.plate) else "not a Turkish format"
        print(
            f"box=({x1},{y1},{x2},{y2}) detector={det.confidence:.2f} "
            f"plate={result.plate} lowest_char={float(result.char_probs.min()):.3f} ({valid})"
        )


if __name__ == "__main__":
    main()
