"""Evaluate burned-area probabilities on a labeled split or a single GeoTIFF."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import rasterio

from dataset import load_config, read_binary, scenes


def confusion(truth, pred, valid):
    """Count burned (positive) and unburned (negative) pixels on the valid grid."""
    y, p, v = (np.asarray(a, dtype=bool) for a in (truth, pred, valid))
    if y.shape != p.shape or y.shape != v.shape:
        raise ValueError("Labels, predictions and validity mask must have the same shape")
    y, p = y[v], p[v]
    tp = int(np.count_nonzero(y & p))
    fp = int(np.count_nonzero(p)) - tp
    fn = int(np.count_nonzero(y)) - tp
    return dict(TP=tp, FP=fp, FN=fn, TN=int(y.size) - tp - fp - fn)


def _percent(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else None


def metrics(counts):
    """Return percentages. Undefined ratios are reported as JSON null."""
    tp, fp, fn, tn = (counts[k] for k in ("TP", "FP", "FN", "TN"))
    return {
        "Precision": _percent(tp, tp + fp),
        "Recall": _percent(tp, tp + fn),
        "F1": _percent(2 * tp, 2 * tp + fp + fn),
        "IoU": _percent(tp, tp + fp + fn),
        "OA": _percent(tp + tn, tp + tn + fp + fn),
        "FPR": _percent(fp, fp + tn),
        "FNR": _percent(fn, fn + tp),
    }


def evaluate_scene(name, probability, mask, valid_mask, threshold):
    with rasterio.open(probability) as src:
        if src.count != 1:
            raise ValueError(f"{probability} must contain a single probability band")
        if src.nodata is not None and 0 <= src.nodata <= 1:
            raise ValueError("Probability NoData must lie outside [0, 1] or be NaN")
        band = src.read(1, masked=True)
        p = band.data
        valid = ~np.ma.getmaskarray(band)
        if np.iscomplexobj(p) or np.any(valid & (~np.isfinite(p) | (p < 0) | (p > 1))):
            raise ValueError(f"{probability} contains values outside [0, 1] or nonfinite values")
        truth, labeled = read_binary(mask, src)
        valid &= labeled
        if valid_mask is not None:
            include, observed = read_binary(valid_mask, src, validity=True)
            valid &= include & observed
        if not valid.any():
            raise ValueError(f"{name} has no valid evaluation pixels")
        c = confusion(truth, p >= threshold, valid)
        row = dict(scene=name, valid_pixels=sum(c.values()), **c, **metrics(c))
        # Use map-plane areas only on projected grids whose units are metres.
        if src.crs and src.crs.is_projected and src.crs.linear_units.lower() in {
            "metre", "meter", "metres", "meters", "m"
        }:
            t = src.transform
            ha = abs(t.a * t.e - t.b * t.d) / 10000
            if not math.isfinite(ha) or ha <= 0:
                raise ValueError(f"{name} has an invalid pixel area")
            burned = c["TP"] + c["FN"]
            row.update(
                reference_area_ha=burned * ha,
                predicted_area_ha=(c["TP"] + c["FP"]) * ha,
                relative_area_bias_percent=_percent(c["FP"] - c["FN"], burned),
            )
    return row


def summarize(rows, threshold):
    """Average defined scene scores equally and also report pooled pixel scores."""
    if not rows:
        raise ValueError("No scenes to evaluate")
    counts = {k: sum(r[k] for r in rows) for k in ("TP", "FP", "FN", "TN")}
    pooled = metrics(counts)
    macro = {}
    for k in pooled:
        values = [r[k] for r in rows if r[k] is not None]
        macro[k] = sum(values) / len(values) if values else None
    return {
        "threshold": threshold,
        "metric_units": "percent",
        "per_scene": rows,
        "macro": macro,
        "pooled": dict(valid_pixels=sum(counts.values()), **counts, **pooled),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--probability", type=Path)
    parser.add_argument("--mask", type=Path, help="Binary reference GeoTIFF")
    parser.add_argument("--valid-mask", type=Path, help="Optional single-scene inclusion mask")
    parser.add_argument("--output", type=Path, help="Metrics JSON file")
    parser.add_argument("--prediction-dir", type=Path, help="Split folder containing probability/")
    args = parser.parse_args()
    if args.probability and args.prediction_dir:
        parser.error("Use --prediction-dir only for a dataset split")
    if bool(args.probability) != bool(args.mask) or (args.valid_mask and not args.probability):
        parser.error("Specify --probability and --mask together, optionally with --valid-mask")

    cfg = load_config(args.config)
    if args.probability:
        jobs = [(args.probability.stem, args.probability, args.mask, args.valid_mask)]
        output = args.output or args.probability.with_suffix(".metrics.json")
    else:
        folder = args.prediction_dir or cfg.output_dir / args.split
        jobs = [
            (s.name, folder / "probability" / (s.name + ".tif"), s.mask, s.valid)
            for s in scenes(cfg.data_root, args.split, labeled=True)
        ]
        output = args.output or folder / "metrics.json"
    if output.suffix.lower() != ".json" or output.is_symlink():
        parser.error("Output must be a .json file, not a symbolic link")
    inputs = [args.config] + [p for job in jobs for p in job[1:] if p is not None]
    destination = output.resolve()
    if (output.exists() and output.stat().st_nlink > 1) or any(
        destination == p.resolve() for p in inputs
    ):
        parser.error("Output cannot overwrite an input file")
    rows = [evaluate_scene(*job, cfg.threshold) for job in jobs]
    report = summarize(rows, cfg.threshold)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Evaluated {len(rows)} scene(s). Metrics saved to {output}")
    print("Mean per scene (%)", json.dumps(report["macro"], allow_nan=False))


if __name__ == "__main__":
    main()
