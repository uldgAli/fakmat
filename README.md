<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="FAKMAT" width="420">
  </picture>
</p>

<p align="center">
  <b>A license plate reader fine-tuned on real parking-gate traffic.</b><br>
  Small, fast, CPU-friendly ONNX model. Turkish plates today, many more plate types tomorrow.
</p>

<p align="center">
  <a href="https://github.com/uldgAli/fakmat/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/uldgAli/fakmat?label=model"></a>
  <a href="LICENSE"><img alt="License: GPL v3" src="https://img.shields.io/badge/license-GPLv3-blue.svg"></a>
  <img alt="Format" src="https://img.shields.io/badge/format-ONNX-005CED">
  <img alt="Accuracy" src="https://img.shields.io/badge/exact%20plate%20accuracy-97.3%25-2ea44f">
</p>

---

FAKMAT is the plate-reading (OCR) model behind the parking access system of a university campus in Istanbul. It reads every car that passes our entry and exit gates, around the clock, on ordinary IP cameras and on a plain CPU server.

We started from an open, general-purpose plate reader and fine-tuned it on thousands of plate crops from our own gates, in daylight, at night, in rain and against headlight glare. Every version is graded on a fixed exam of **582 plate crops that a person checked one by one**, and a new version can only replace the old one if it scores higher.

This repository publishes **the trained model only**: the weights, their configuration, a model card and ready-to-run examples. Our training images and the rest of our parking system are not part of it.

## At a glance

| | |
|---|---|
| Task | Read the text of a cropped license plate image |
| Plates | Turkish (`34 ABC 123` style). Multi-country support is on the [roadmap](https://github.com/uldgAli/fakmat/wiki/Roadmap) |
| Exam result | **566 / 582 plates fully correct (97.3%)**. The base model scored 553 / 582 (95.0%) |
| Speed | ~10 ms per plate on an Intel Core i7-8700 CPU (ONNX Runtime, batch 1) |
| Size | 5.3 MB ONNX |
| Input | RGB plate crop, resized to 128 × 64 |
| Output | Up to 10 characters (`0-9`, `A-Z`), a confidence per character, and a country guess |
| Based on | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) `cct-s-v2-global` (MIT) |
| License | [GPL-3.0](LICENSE) |

## Quick start

```bash
git clone https://github.com/uldgAli/fakmat.git
cd fakmat
python3 -m venv venv && source venv/bin/activate
pip install -r examples/requirements.txt

# Read a plate crop
python examples/read_crop.py examples/samples/plate-34DMO101.jpg
# examples/samples/plate-34DMO101.jpg   34DMO101   lowest char confidence 0.841   region Turkey

# Find and read every plate in a full camera frame
python examples/read_image.py examples/samples/scene-34DMO101.jpg
# box=(487,517,790,585) detector=0.50 plate=34DMO101 lowest_char=0.874 (valid)
```

Prefer not to clone? Download `fakmat-model-v1.2.zip` from the [latest release](https://github.com/uldgAli/fakmat/releases/latest). It holds the same model files.

### Use it in your own code

```python
from fast_plate_ocr import LicensePlateRecognizer

reader = LicensePlateRecognizer(
    onnx_model_path="models/fakmat-v1.2.onnx",
    plate_config_path="models/fakmat-v1.2.yaml",
    device="cpu",
)
result = reader.run("plate.jpg", return_confidence=True)[0]
print(result.plate, result.char_probs.min(), result.region)
```

Want no extra dependencies? [`examples/onnx_only.py`](examples/onnx_only.py) runs the model with ONNX Runtime alone. The full input/output contract is on the [Using the model](https://github.com/uldgAli/fakmat/wiki/Using-the-Model) wiki page.

## What is in this repository

```text
models/
  fakmat-v1.2.onnx      the model
  fakmat-v1.2.yaml      alphabet, input size and country list the model expects
  SHA256SUMS            checksums for both files
examples/
  read_crop.py          read cropped plates
  read_image.py         detect plates in a full frame, then read them
  onnx_only.py          ONNX Runtime only, no fast-plate-ocr
  requirements.txt      pinned, tested versions
  samples/              synthetic images (no real vehicles)
MODEL_CARD.md           what the model is for, how it was trained and tested, its limits
THIRD_PARTY_NOTICES.md  licenses of the base model and datasets
```

## How it was built

1. **Base model.** fast-plate-ocr's `cct-s-v2-global`, a small Compact Convolutional Transformer that already reads plates from 60+ countries.
2. **Data.** Plate crops cut from our gate cameras' event photos. A crop is only used when its label comes from a trusted source: an operator's confirmation, the registered vehicle list, or the same plate seen on at least three different days. Two public Turkish plate datasets (CC BY 4.0) were added on top.
3. **A fair exam.** Plates are split into train / validation / test by a hash of the plate text, so the same car never appears on both sides. All 582 test crops were checked by a person.
4. **Fine-tuning.** Trained on CPU with fast-plate-ocr, then exported to ONNX.
5. **Continuous learning.** Every night the model retrains on newly confirmed plates. A new version is kept only if it beats the current one on the exam, and it goes live only after a person approves it.

The full story, with every number, is on the wiki: [How FAKMAT was built](https://github.com/uldgAli/fakmat/wiki/How-FAKMAT-Was-Built).

## Roadmap

FAKMAT is trained on Turkish plates today. The architecture under it is multi-country, and the plan is to grow FAKMAT into a reader for **many plate types**: other countries, two-line plates, motorcycle plates and special series. Labeled data and test results for other formats are very welcome. See [Roadmap](https://github.com/uldgAli/fakmat/wiki/Roadmap).

## Documentation

The [wiki](https://github.com/uldgAli/fakmat/wiki) covers everything in detail:

- [Quick Start](https://github.com/uldgAli/fakmat/wiki/Quick-Start)
- [Installation](https://github.com/uldgAli/fakmat/wiki/Installation)
- [Using the Model](https://github.com/uldgAli/fakmat/wiki/Using-the-Model)
- [Model Card](https://github.com/uldgAli/fakmat/wiki/Model-Card)
- [How FAKMAT Was Built](https://github.com/uldgAli/fakmat/wiki/How-FAKMAT-Was-Built)
- [Evaluation](https://github.com/uldgAli/fakmat/wiki/Evaluation)
- [Fine-Tuning on Your Own Plates](https://github.com/uldgAli/fakmat/wiki/Fine-Tuning)
- [Roadmap](https://github.com/uldgAli/fakmat/wiki/Roadmap)
- [FAQ](https://github.com/uldgAli/fakmat/wiki/FAQ)

## Privacy

No real plate, vehicle or person is published here. The training images stay on our own servers. The sample images in `examples/samples/` are synthetic drawings.

## License

FAKMAT is released under the [GNU General Public License v3.0](LICENSE). The base model it was fine-tuned from is MIT-licensed, and two of the datasets used are CC BY 4.0; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
