# SSDFNet

The **Semantic–Spectral Differential Fusion Network (SSDFNet)** maps burned areas from paired pre- and post-fire RGB+NIR images. It combines spectral changes with spatial context without using shortwave infrared bands.

This repository provides the [PyTorch model](ssdfnet/models/ssdfnet_nr_fixed.py), [joint loss](ssdfnet/losses/hybrid_loss.py), and [synthetic tests](tests/test_ssdfnet.py). It excludes imagery, reference labels, trained weights, and the full training and evaluation pipelines. The examples verify the implementation and do not reproduce the reported mapping accuracy.

## Quick start

Run these commands in a Python 3.10 environment. The examples and tests were checked with PyTorch 1.13.1, CUDA 11.6, and NumPy 1.24.4. To use that CUDA build, install the [matching PyTorch package](https://pytorch.org/get-started/previous-versions/) first.

```bash
git clone --branch v0.1.0 https://github.com/zyj-LGTM/SSDFNet.git
cd SSDFNet
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Input and output

Use co-registered surface reflectance in `[0, 1]`. Stack the pre-fire channels first, then the post-fire channels. Each image uses red, green, blue, and NIR in that order (Sentinel-2 B4, B3, B2, B8).

| Tensor | Shape | Meaning |
| --- | --- | --- |
| Input | `[N, 8, H, W]` | Two four-band images per sample |
| Output | `[N, 1, H, W]` | One burned-class logit per pixel |
| Target and optional mask | `[N, 1, H, W]` each | Float tensors with 1 for burned or valid, respectively |

The study used 256 × 256 patches. For the default model, use multiples of 16 with at least 32 pixels per side.

## Example

This example uses random inputs and untrained weights. Load trained weights before interpreting probabilities.

```python
import torch
from ssdfnet import SSDFNet

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SSDFNet().to(device).eval()
x = torch.rand(1, 8, 256, 256, device=device)
with torch.inference_mode():
    probability = model(x).sigmoid()
print(probability.shape)  # torch.Size([1, 1, 256, 256])
```

To compute the training loss and gradients, continue with the same model and input. Pass the images and auxiliary outputs to the loss to include the spectral and auxiliary terms.

```python
from ssdfnet.losses import study_loss

model.train()
target = (x[:, :1] > 0.8).float()  # synthetic labels
valid = torch.ones_like(target)
logits, aux = model.forward_train(x)
criterion = study_loss(epoch=35).to(device)
loss = criterion(logits, target, imgs=x, aux_dict=aux, valid_mask=valid)
loss.backward()
```

## Relation to the study

The [adaptive spectral difference module](ssdfnet/models/nrdm.py) (ASDM) retains the identifier `nrdm` for checkpoint compatibility. [MDCM](ssdfnet/models/mdcm.py) models multiscale context. [HCGF](ssdfnet/models/fusion.py) fuses difference and semantic features at each scale.

Call [`study_loss(epoch)`](ssdfnet/losses/__init__.py) at the start of each epoch, counting from 1. It sets the positive class weight cap to 2.5 and applies the study's schedules for deep supervision and uncertainty. The generic `HybridPaperLoss()` defaults differ.

## Citation and license

Please cite the [versioned software record](CITATION.cff) when using this implementation. The code is available under the [MIT License](LICENSE).
