"""Create a physically spaced local chart without editing the parent mesh."""

import argparse
import json
from pathlib import Path
import numpy as np
import tifffile as tf
from metric import fit, raster, frame
from source_io import fetch, save_mesh

catalog = json.loads(Path(__file__).with_name("samples.json").read_text())


def load(name):
    def file(key):
        return (
            fetch(catalog[name]["mesh"] + "/" + key)
            if name in catalog
            else Path(name) / key
        )

    meta = json.loads(file("meta.json").read_text())
    scale = np.array(meta["scale"])
    if (
        scale.shape != (2,)
        or not np.isfinite(scale).all()
        or not np.allclose(scale, scale[0])
        or scale[0] <= 0
    ):
        raise ValueError("expected isotropic mesh metadata")
    path = file("x.tif").parent
    if any(path.glob("mask*")):
        raise ValueError("bake mask into -1 first")
    xyz = np.stack([tf.imread(file(ax + ".tif")) for ax in "xyz"], -1)
    return xyz.astype(float), 1 / scale[0]


def run(name, row, col, size, step, dest, preview):
    xyz, pitch = load(name)
    if min(row, col) < 0 or size < 2 or size > 96:
        raise ValueError("bad tile")
    tile = xyz[row : row + size + 1, col : col + size + 1]
    if tile.shape != (size + 1, size + 1, 3):
        raise ValueError("outside mesh")
    uv = fit(tile)
    out, index, origin = raster(tile, uv, step)
    good = index[..., 0] >= 0
    index[good] += np.array([col, row])
    dest.mkdir(parents=True, exist_ok=False)
    save_mesh(dest / "regular.tifxyz", out, good, step)
    np.savez_compressed(
        dest / "correspondence.npz",
        parent_col_row=index,
        chart_col_row=(uv / step + origin).reshape(*tile.shape[:2], 2),
        source=np.array(name),
        row_col_size=np.array([row, col, size]),
        step=step,
    )
    print(dest, good.sum(), "valid nodes", out.shape[:2])
    if preview:
        from show_ct import draw

        xy, _, _, _, _, local = frame(tile)
        draw(
            catalog[name]["ct"], tile, [xy * pitch, xy * local, uv], dest / "local.png"
        )
    return out, index


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="sample ID, or a local tifxyz directory")
    p.add_argument("row", type=int)
    p.add_argument("col", type=int)
    p.add_argument("dest", type=Path)
    p.add_argument("--size", default=16, type=int)
    p.add_argument("--step", default=4.0, type=float)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    if a.preview and a.source not in catalog:
        p.error("preview needs a catalog CT")
    run(a.source, a.row, a.col, a.size, a.step, a.dest, a.preview)
