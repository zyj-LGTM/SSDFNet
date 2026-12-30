"""Paired, co-registered RGB+NIR GeoTIFFs and binary reference masks."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import rasterio
import yaml


@dataclass(frozen=True)
class Config:
    data_root: Path = Path("dataset")
    output_dir: Path = Path("runs")
    input_scale: float = 1.0
    device: str = "cuda"
    seed: int = 42
    epochs: int = 100
    batch_size: int = 8
    patch_size: int = 256
    patches_per_scene: int = 4
    learning_rate: float = 1e-4
    stride: int = 128
    threshold: float = 0.5


def load_config(path="config.yaml"):
    path = Path(path).resolve()
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Expected a YAML mapping of settings")
    unknown = set(values) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown configuration keys: {unknown}")
    for key in ("data_root", "output_dir"):
        value = values.get(key, str(getattr(Config, key)))
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Specify a directory for {key}")
        values[key] = (path.parent / Path(value).expanduser()).resolve()
    cfg = Config(**values)
    for key in ("epochs", "batch_size", "patch_size", "stride", "patches_per_scene"):
        value = getattr(cfg, key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(cfg.seed) is not int or not 0 <= cfg.seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    for key in ("input_scale", "learning_rate", "threshold"):
        value = getattr(cfg, key)
        if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if cfg.threshold > 1:
        raise ValueError("threshold must be in (0, 1]")
    if cfg.patch_size < 32 or cfg.patch_size % 16 or cfg.stride > cfg.patch_size:
        raise ValueError("Use patch_size >= 32 divisible by 16, and stride <= patch_size")
    if cfg.device not in ("cuda", "cpu"):
        raise ValueError("device must be cuda or cpu")
    if cfg.output_dir == cfg.data_root or cfg.data_root in cfg.output_dir.parents:
        raise ValueError("Keep output_dir outside data_root")
    return cfg


@dataclass(frozen=True)
class Scene:
    name: str
    before: Path
    after: Path
    mask: Path | None = None
    valid: Path | None = None


def _index(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing input directory: {folder}")
    result = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}:
            if path.stem in result:
                raise ValueError(f"Duplicate scene ID {path.stem} in {folder}")
            result[path.stem] = path
    if not result:
        raise ValueError(f"No GeoTIFFs found in {folder}")
    return result


def scenes(root, split, labeled=True):
    """Match by scene ID. Never silently discard unmatched files."""
    base = Path(root) / split
    before = _index(base / "before")
    after = _index(base / "after")
    masks = _index(base / "mask") if labeled else None
    valid = _index(base / "valid") if (base / "valid").exists() else None
    for key, files in (("after", after), ("mask", masks), ("valid", valid)):
        if files is not None and files.keys() != before.keys():
            mismatch = sorted(files.keys() ^ before.keys())
            raise ValueError(f"Unmatched scene IDs in {base / key}: {mismatch[:5]}")
    return [
        Scene(name, path, after[name], masks[name] if masks else None,
              valid[name] if valid else None)
        for name, path in before.items()
    ]


def check_grid(src, reference):
    if (src.shape != reference.shape or src.crs != reference.crs
            or src.transform != reference.transform):
        raise ValueError(f"Grid mismatch: {src.name} and {reference.name}")


def read_binary(path, reference, *, validity=False):
    """Return the binary values and a separate valid-data mask."""
    with rasterio.open(path) as src:
        check_grid(src, reference)
        if src.count != 1:
            raise ValueError(f"Expected one mask band: {path}")
        if src.nodata == 1 or (not validity and src.nodata == 0):
            raise ValueError(f"Label classes and NoData must be distinct: {path}")
        values = src.read(1)
        valid = (src.read_masks(1) > 0) & np.isfinite(values)
        if np.any(valid & (values != 0) & (values != 1)):
            raise ValueError(f"Expected a 0/1 mask with separate NoData: {path}")
        return (values == 1) & valid, valid


def _image(src, scale):
    if src.count != 4:
        raise ValueError(f"Expected four bands in R, G, B, NIR order: {src.name}")
    if rasterio.enums.ColorInterp.alpha in src.colorinterp:
        raise ValueError(f"Export RGB+NIR without an alpha channel: {src.name}")
    x = src.read(out_dtype="float32")
    valid = (src.read_masks() > 0).all(axis=0) & np.isfinite(x).all(axis=0)
    x[:, ~valid] = 0
    x /= scale
    if x.max() > 2:
        raise ValueError(f"Check input_scale and image NoData for {src.name}")
    return np.clip(x, 0, 1, out=x), valid


def read_scene(scene, scale):
    """Return an eight-channel float array, optional target, and valid pixels."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("input_scale must be finite and positive")
    with rasterio.open(scene.before) as first, rasterio.open(scene.after) as second:
        check_grid(second, first)
        pre, valid = _image(first, scale)
        post, post_valid = _image(second, scale)
        valid &= post_valid
        pre[:, ~valid] = 0
        post[:, ~valid] = 0
        if scene.valid is not None:
            keep, available = read_binary(scene.valid, first, validity=True)
            valid &= keep & available
        target = None
        if scene.mask is not None:
            target, labeled = read_binary(scene.mask, first)
            valid &= labeled
    if not valid.any():
        raise ValueError(f"No common valid pixels in {scene.name}")
    return np.concatenate((pre, post)), target, valid
