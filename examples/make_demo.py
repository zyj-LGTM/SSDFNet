"""Create a tiny synthetic GeoTIFF dataset for testing the SSDFNet workflow."""

import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


def make_scene(root, split, scene, height, width):
    rng = np.random.default_rng(42 + scene)
    y, x = np.ogrid[:height, :width]
    cx, cy = rng.uniform(0.4, 0.6, 2)
    burned = ((x / width - cx) / 0.23) ** 2 + ((y / height - cy) / 0.29) ** 2 < 1
    invalid = (x < 2) | (y < 2)

    before = np.array([0.12, 0.17, 0.09, 0.48])[:, None, None]
    before = before + rng.normal(0, 0.025, (4, height, width))
    after = before + rng.normal(0, 0.01, before.shape)
    after[:, burned] += np.array([0.04, -0.06, -0.02, -0.31])[:, None]
    mask = burned.astype("uint8")[None]
    mask[:, invalid] = 255

    # Arbitrary 10 m UTM grids. The scenes do not represent real fires.
    transform = from_origin(500000 + scene * 2000, 4500000, 10, 10)
    for kind, data in (("before", before), ("after", after), ("mask", mask)):
        nodata = 255 if kind == "mask" else -9999
        if kind != "mask":
            data = data.clip(0, 1).astype("float32")
            data[:, invalid] = nodata
        folder = root / "dataset" / split / kind
        folder.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            folder / f"scene_{scene:02d}.tif", "w", driver="GTiff",
            height=height, width=width, count=data.shape[0], dtype=data.dtype,
            crs="EPSG:32631", transform=transform, nodata=nodata,
        ) as dst:
            dst.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("demo"))
    root = parser.parse_args().output_dir
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"{root} already exists. Choose a new --output-dir.")

    make_scene(root, "train", 1, 82, 94)
    make_scene(root, "train", 2, 84, 90)
    make_scene(root, "val", 3, 51, 87)
    make_scene(root, "test", 4, 77, 93)
    config = root / "config.yaml"
    config.write_text(
        "data_root: dataset\noutput_dir: runs\nepochs: 12\nbatch_size: 2\n"
        "patch_size: 64\nstride: 32\ninput_scale: 1\n",
        encoding="utf-8",
    )
    print("Synthetic data only. Run these commands from the repository root:")
    for script in ("train", "predict", "evaluate"):
        print(f'python {script}.py --config "{config.as_posix()}"')


if __name__ == "__main__":
    main()
