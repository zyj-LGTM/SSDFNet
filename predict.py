"""Map one image pair or a dataset split using an SSDFNet checkpoint."""
from __future__ import annotations

import argparse
from itertools import islice, product
from pathlib import Path

import numpy as np
import rasterio
import torch

from dataset import Scene, load_config, read_scene, scenes
from ssdfnet import SSDFNet


def get_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check your PyTorch installation and device setting.")
    return torch.device(name)


def _starts(length, patch, stride):
    last = length - patch
    return list(range(0, last, stride)) + [last]


@torch.inference_mode()
def predict_array(model, image, cfg, device):
    """Blend overlapping probabilities and remove padding before evaluation."""
    model.eval()
    _, h, w = image.shape
    p = cfg.patch_size
    pad = ((0, 0), (0, max(0, p - h)), (0, max(0, p - w)))
    if h < p or w < p:
        image = np.pad(image, pad, mode="reflect")
    height, width = image.shape[-2:]
    coords = product(_starts(height, p, cfg.stride), _starts(width, p, cfg.stride))
    axis = (np.arange(p, dtype=np.float32) - p // 2) / (p / 4)
    g = np.exp(-0.5 * axis**2)
    window = np.outer(g, g)
    total = np.zeros((height, width), dtype=np.float32)
    mass = np.zeros_like(total)
    while batch := list(islice(coords, cfg.batch_size)):
        patches = np.stack([image[:, y:y+p, x:x+p] for y, x in batch])
        logits = model(torch.from_numpy(patches).to(device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite prediction logits")
        scores = logits.sigmoid()[:, 0].cpu().numpy()
        for (y, x), score in zip(batch, scores):
            total[y:y+p, x:x+p] += score * window
            mass[y:y+p, x:x+p] += window
    return total[:h, :w] / mass[:h, :w]


def write_maps(scene, folder, probability, valid, threshold):
    with rasterio.open(scene.before) as src:
        profile = dict(driver="GTiff", height=src.height, width=src.width, count=1,
                       transform=src.transform, crs=src.crs, compress="deflate")
    outputs = [
        ("probability", probability, "float32", -9999.0),
        ("burned", probability >= threshold, "uint8", 255),
    ]
    inputs = {p.resolve() for p in (scene.before, scene.after, scene.mask, scene.valid) if p}
    paths = [folder / kind / (scene.name + ".tif") for kind, *_ in outputs]
    for path in paths:
        if path.resolve() in inputs or path.is_symlink():
            raise ValueError(f"Choose another output directory to protect the input: {path}")
        if path.exists():
            raise FileExistsError(f"{path} already exists. Choose a new --output-dir.")
    for path, (_, data, dtype, nodata) in zip(paths, outputs):
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", dtype=dtype, nodata=nodata, **profile) as dst:
            dst.write(np.where(valid, data, nodata).astype(dtype), 1)
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--checkpoint", type=Path, help="Trusted SSDFNet weights")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--valid-mask", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--input-scale", type=float, help="Divisor for these input images")
    args = parser.parse_args()
    if bool(args.before) != bool(args.after) or (args.valid_mask and not args.before):
        parser.error("Provide --before and --after together, optionally with --valid-mask")
    cfg = load_config(args.config)
    scale = cfg.input_scale if args.input_scale is None else args.input_scale
    if args.before:
        jobs = [Scene(args.before.stem, args.before, args.after, valid=args.valid_mask)]
        folder = args.output_dir or cfg.output_dir / "prediction"
    else:
        jobs = scenes(cfg.data_root, args.split, labeled=False)
        folder = args.output_dir or cfg.output_dir / args.split
    path = args.checkpoint or cfg.output_dir / "best.pt"
    if not path.is_file():
        parser.error(f"No checkpoint at {path}. Train first or supply --checkpoint.")
    device = get_device(cfg.device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = SSDFNet()
    weights = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(weights, strict=True)
    model.to(device)
    for scene in jobs:
        image, _, valid = read_scene(scene, scale)
        probability = predict_array(model, image, cfg, device)
        write_maps(scene, folder, probability, valid, cfg.threshold)


if __name__ == "__main__":
    main()
