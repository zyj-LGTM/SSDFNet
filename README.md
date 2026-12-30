# SSDFNet

**Semantic–Spectral Differential Fusion Network** for burned-area mapping from paired pre- and post-fire RGB+NIR imagery.

Train on your own labeled GeoTIFFs, predict on a new image pair, and evaluate against reference masks. **No pretrained weights are included.** The model, [joint loss](ssdfnet/losses/hybrid_loss.py), and [loss schedule](ssdfnet/losses/__init__.py) are unchanged from v0.1.0.

[Installation](#installation) · [Synthetic demo](#synthetic-demo) · [Your data](#your-data) · [Training and evaluation](#training-and-evaluation) · [New image pair](#new-image-pair)

## Installation

Use a fresh Python 3.10 environment with a [PyTorch build suitable for your GPU](https://pytorch.org/get-started/locally/). The scripts default to CUDA. The workflow was tested on an NVIDIA RTX A4000 using PyTorch 1.13.1, CUDA 11.6, NumPy 1.26.4, Rasterio 1.4.4, and PyYAML 6.0.3.

```bash
git clone --branch v0.2.0 https://github.com/zyj-LGTM/SSDFNet.git
cd SSDFNet
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

If you downloaded the ZIP, extract it, open the folder containing `train.py`, and run the last two commands.

## Synthetic demo

Run from the repository root. The example creates a separate `demo/` folder, trains for 12 short epochs, and writes maps and scores under `demo/runs/val/`. The simulated burns have deliberately simple shapes and spectral changes. Demo scores do not measure performance on real fires.

```bash
python examples/make_demo.py
python train.py --config demo/config.yaml
python predict.py --config demo/config.yaml
python evaluate.py --config demo/config.yaml
```

## Your data

Use the same filename stem for all files belonging to a scene. Each folder can contain multiple `.tif` or `.tiff` files. Keep all images from the same fire event in one split to avoid leakage.

```text
dataset/
├── train/
│   ├── before/fire01.tif
│   ├── after/fire01.tif
│   └── mask/fire01.tif
├── val/
│   ├── before/fire02.tif
│   ├── after/fire02.tif
│   └── mask/fire02.tif
└── test/                  # optional, same layout
```

| Input | Required format |
| --- | --- |
| `before/`, `after/` | Four bands in red, green, blue, NIR order (Sentinel-2 B4, B3, B2, B8). An alpha channel cannot replace NIR. |
| `mask/` | One band. 0 = unburned, 1 = burned. Use a distinct NoData value such as 255. Required for training and evaluation only. |
| `valid/` | Optional one-band inclusion mask for each scene in the split. 1 = include, 0 = exclude. Supply your own cloud, water, or study-area exclusions here. |

- Co-register each pair and its masks before use. Dimensions, coordinate reference system, and affine transform must match.
- Set `input_scale` in [config.yaml](config.yaml) to 1 for reflectance or 10000 for reflectance multiplied by 10000. Values are divided by this scale and clipped to [0, 1]. Mark missing observations as NoData. Unmarked zeros are treated as data.
- Paths in the YAML file are relative to its location. Each scene is read into host memory. Crop large mosaics into manageable scenes first.

## Training and evaluation

Set `data_root` and choose an unused `output_dir` in [config.yaml](config.yaml). The defaults use `dataset/` and `runs/`. Include valid burned pixels in both training and validation.

```bash
python train.py
python predict.py
python evaluate.py
```

| Output | Contents |
| --- | --- |
| `runs/best.pt` | Model weights from the first epoch with the highest mean validation scene IoU |
| `runs/history.csv` | Learning rate, training loss, validation IoU, and update count by epoch |
| `runs/val/probability/` | Georeferenced probabilities, float32, NoData = −9999 |
| `runs/val/burned/` | Binary maps, uint8, 1 if probability ≥ threshold, NoData = 255 |
| `runs/val/metrics.json` | Per-scene, equally weighted scene-mean, and pooled pixel metrics |

Training uses AdamW and the epoch-dependent loss weights. Prediction blends overlapping windows with Gaussian weights. Defaults are 256 × 256 pixels, stride 128, and threshold 0.5. Smaller scenes are padded and cropped back to their original extent. Reduce `batch_size` if GPU memory is limited.

The default commands evaluate the validation split used for model selection. For an independent test, prepare a separate `test/` split and run the following commands.

```bash
python predict.py --split test
python evaluate.py --split test
```

Scores are percentages. Undefined scores are `null` and excluded from the corresponding scene mean. For projected grids in metres, the report also gives per-scene areas in hectares and relative burned-area bias. Only valid pixels enter the metrics.

## New image pair

After training, run prediction without reference labels. Use only trusted checkpoints. Adjust `--input-scale` to the storage scale of the new images.

```bash
python predict.py --before pre.tif --after post.tif --checkpoint runs/best.pt --input-scale 10000 --output-dir maps
```

The output filenames use the pre-fire image stem. If labels are available, evaluate the probability map directly.

```bash
python evaluate.py --probability maps/probability/pre.tif --mask reference.tif --output maps/metrics.json
```

Use a fresh prediction directory for each run. If you change `--output-dir` for a split, pass the same directory as `--prediction-dir` to `evaluate.py`.

## Model interface

The [PyTorch model](ssdfnet/models/ssdfnet_nr_fixed.py) takes `[N, 8, H, W]` tensors with pre-fire channels first and returns one logit per pixel. Use dimensions divisible by 16 and at least 32 pixels per side when calling the model directly.

```python
import torch
from ssdfnet import SSDFNet

model = SSDFNet()
model.load_state_dict(torch.load("runs/best.pt", map_location="cpu", weights_only=True))
model = model.cuda().eval()
x = torch.rand(1, 8, 256, 256, device="cuda")  # synthetic input for a shape check
with torch.inference_mode():
    probability = model(x).sigmoid()
print(probability.shape)  # torch.Size([1, 1, 256, 256])
```

## Scope and citation

SSDFNet uses [adaptive spectral differencing](ssdfnet/models/nrdm.py) (ASDM), [multiscale difference context modeling](ssdfnet/models/mdcm.py) (MDCM), and [hierarchical context-guided fusion](ssdfnet/models/fusion.py) (HCGF). The identifier `nrdm` is retained for checkpoint compatibility.

The general training script samples valid and burned pixels and selects weights by mean scene IoU. The study used a custom sampler and event-level aggregation. This release excludes study data, weights, and baseline models. Running the demo does not reproduce the paper's results.

Please cite [this software version](CITATION.cff). The code is distributed under the [MIT License](LICENSE).
