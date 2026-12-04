# Third-party notices

FAKMAT is released under the GNU General Public License v3.0 (see `LICENSE`). It was built on the following work, whose licenses still apply to the parts they cover.

## Base model: fast-plate-ocr

FAKMAT was fine-tuned from the `cct-s-v2-global` weights and model configuration published by the fast-plate-ocr project.

- Project: https://github.com/ankandrew/fast-plate-ocr
- License: MIT

```
MIT License

Copyright (c) 2024 ankandrew

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Plate detector used in the examples: open-image-models

`examples/read_image.py` uses the `yolo-v9-t-640-license-plate-end2end` detector, which the library downloads on first use. It is not part of FAKMAT and is not redistributed here.

- Project: https://github.com/ankandrew/open-image-models
- License: MIT

## Datasets used for training

Crops from these public datasets were added to the training data. The images themselves are not redistributed here.

| Dataset | Source | License |
|---|---|---|
| Turkish Number Plates | https://universe.roboflow.com/plakatanima-vnt3k/turkish-number-plates | CC BY 4.0 |
| Turkish License Plate 250 | https://zenodo.org/records/23369685 | CC BY 4.0 |

CC BY 4.0: https://creativecommons.org/licenses/by/4.0/

## Logo typeface

The FAKMAT wordmark in `assets/` is drawn from the outlines of the Archivo typeface (weight 800), converted to vector paths.

- Project: https://github.com/Omnibus-Type/Archivo
- License: SIL Open Font License 1.1 (https://openfontlicense.org)
