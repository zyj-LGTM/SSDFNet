# SSDFNet

SSDFNet (Semantic–Spectral Differential Fusion Network) maps burned areas from paired pre- and post-fire RGB+NIR imagery. It combines adaptive spectral differencing with spatial semantic features through hierarchical context-guided fusion.

This repository contains the [model](ssdfnet/models/) and its [joint loss](ssdfnet/losses/hybrid_loss.py).

## Installation

Use Python 3.10 and run the following command from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Example

Stack the pre-fire and post-fire images in that order, with R, G, B and NIR at each date. Use aligned reflectance values in [0, 1] and spatial dimensions divisible by 16.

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

This example checks the input and output shapes with random data and untrained weights. Burned-area prediction requires trained weights.
