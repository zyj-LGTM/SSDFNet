"""Train SSDFNet on a user-defined split and select a checkpoint by mean scene IoU."""
from __future__ import annotations

import argparse
import csv
import math
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from dataset import load_config, read_scene, scenes
from evaluate import confusion, metrics
from predict import get_device, predict_array
from ssdfnet import SSDFNet
from ssdfnet.losses import study_loss


class TrainingPatches(IterableDataset):
    """Stream one scene at a time. Padding is never a training label."""

    def __init__(self, samples, cfg, epoch):
        self.samples = samples
        self.cfg = cfg
        self.epoch = epoch

    def __iter__(self):
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + self.epoch)
        size = cfg.patch_size
        has_burned = False
        for idx in rng.permutation(len(self.samples)):
            x, target, valid = read_scene(self.samples[idx], cfg.input_scale)
            h, w = valid.shape
            padding = ((0, max(0, size - h)), (0, max(0, size - w)))
            if h < size or w < size:
                x = np.pad(x, ((0, 0), *padding), mode="reflect")
                valid = np.pad(valid, padding)
                target = np.pad(target, padding)
            positives = np.flatnonzero(target & valid)
            has_burned |= bool(positives.size)
            observed = np.flatnonzero(valid)
            for _ in range(cfg.patches_per_scene):
                # Keep a valid anchor inside the crop, even in sparsely labeled scenes.
                pool = positives if positives.size and rng.random() < 0.5 else observed
                cy, cx = divmod(int(rng.choice(pool)), valid.shape[1])
                top = rng.integers(max(0, cy - size + 1), min(cy, valid.shape[0] - size) + 1)
                left = rng.integers(max(0, cx - size + 1), min(cx, valid.shape[1] - size) + 1)
                axes = tuple(axis for axis in (-2, -1) if rng.random() < 0.5)

                def crop(a):
                    patch = a[:, top:top+size, left:left+size]
                    return torch.from_numpy(np.flip(patch, axes).astype(np.float32, copy=True))

                yield crop(x), crop(target[None]), crop(valid[None])
        if not has_burned:
            raise ValueError("No valid burned pixels in train/. Check labels and masks.")


def learning_rate(cfg, epoch):
    warmup = min(15, cfg.epochs // 2)
    if epoch <= warmup:
        return cfg.learning_rate * epoch / warmup
    if cfg.epochs == 1:
        return cfg.learning_rate
    fraction = (epoch - warmup) / (cfg.epochs - warmup)
    return cfg.learning_rate * (0.05 + 0.475 * (1 + math.cos(math.pi * fraction)))


def _float_tree(value):
    if isinstance(value, dict):
        return {key: _float_tree(v) for key, v in value.items()}
    return value.float()


def validate(model, samples, cfg, device):
    scores = []
    has_burned = False
    for scene in samples:
        x, target, valid = read_scene(scene, cfg.input_scale)
        has_burned |= bool((target & valid).any())
        prediction = predict_array(model, x, cfg, device) >= cfg.threshold
        score = metrics(confusion(target, prediction, valid))["IoU"]
        if score is not None:
            scores.append(score)
    if not has_burned:
        raise ValueError("No valid burned pixels in val/. Check labels and masks.")
    return sum(scores) / len(scores)


def save_weights(model, path):
    # Keep numeric scores in history.csv. PyTorch 1.13's restricted loader
    # cannot read Python floats stored as checkpoint metadata.
    tmp = path.with_suffix(".pt.tmp")
    with tmp.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    tmp.replace(path)


def train(cfg):
    device = get_device(cfg.device)
    training = scenes(cfg.data_root, "train")
    validation = scenes(cfg.data_root, "val")
    training_images = {path.resolve() for s in training for path in (s.before, s.after)}
    if any(p.resolve() in training_images for s in validation for p in (s.before, s.after)):
        raise ValueError("Training and validation must use separate scenes")
    if {s.name for s in training} & {s.name for s in validation}:
        warnings.warn("Repeated scene IDs. Check that fire events do not overlap across splits.")
    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / "best.pt"
    history = out / "history.csv"
    if best_path.exists() or history.exists():
        raise FileExistsError(f"Existing run in {out}. Set a new output_dir in the config.")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    model = SSDFNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)
    amp = device.type == "cuda"
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best = -1.0
    with history.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "lr", "loss", "val_mean_iou_percent", "updates"])
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            lr = learning_rate(cfg, epoch)
            for group in optimizer.param_groups:
                group["lr"] = lr
            criterion = study_loss(epoch).to(device)
            loader = DataLoader(TrainingPatches(training, cfg, epoch), batch_size=cfg.batch_size)
            total, seen, updates = 0.0, 0, 0
            for batch in loader:
                x, y, valid = (a.to(device) for a in batch)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits, aux = model.forward_train(x)
                loss = criterion(logits.float(), y, imgs=x, aux_dict=_float_tree(aux),
                                 valid_mask=valid)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                                      error_if_nonfinite=not amp)
                scaler.step(optimizer)
                scaler.update()
                updates += int(torch.isfinite(norm).item())
                total += loss.item() * len(x)
                seen += len(x)
            if not updates:
                raise FloatingPointError("No finite gradient updates in this epoch")
            score = validate(model, validation, cfg, device)
            if score > best:
                best = score
                save_weights(model, best_path)
            writer.writerow([epoch, lr, total / seen, score, updates])
            stream.flush()
            print(f"Epoch {epoch}/{cfg.epochs}  loss {total / seen:.4f}  "
                  f"validation IoU {score:.2f}%  best {best:.2f}%", flush=True)
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    train(load_config(parser.parse_args().config))
