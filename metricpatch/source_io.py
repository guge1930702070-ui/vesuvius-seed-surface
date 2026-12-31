"""I/O adapted from the parent project, MIT. No seed tracing is used."""

import concurrent.futures
import itertools
import json
from pathlib import Path
import time
import urllib.request
import numpy as np
import tifffile
import imagecodecs

BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
CACHE = Path("s3")


def fetch(key):
    """Cache only complete objects. Missing data is an error, never a black patch."""
    if ".." in key or key.startswith(("/", "\\")) or ":" in key or "\\" in key:
        raise ValueError("Expected a relative key")
    path = CACHE / key
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        try:
            with urllib.request.urlopen(BUCKET + key, timeout=40) as response:
                content = response.read()
                if len(content) != int(
                    response.headers.get("Content-Length", len(content))
                ):
                    raise OSError("Short download")
            temp = path.with_suffix(path.suffix + ".partial")
            temp.write_bytes(content)
            temp.replace(path)
            return path
        except OSError:
            if i == 2:
                raise
            time.sleep(1 + i)


def box(key, low, high):
    """Inclusive XYZ limits, ZYX block, level-0 uint8 Vesuvius Zarr v2."""
    meta = json.loads(fetch(key + "/.zarray").read_text())
    step = np.array(meta["chunks"])
    codec = meta["compressor"]
    if (
        meta["dtype"] not in ("|u1", "<u1")
        or meta["order"] != "C"
        or meta.get("filters")
        or meta.get("dimension_separator") != "/"
        or (codec and codec["id"] != "blosc")
    ):
        raise ValueError("Requires uint8 C-order Zarr v2, slash keys, raw or Blosc")
    a = np.floor(low[::-1]).astype(int)
    b = np.ceil(high[::-1]).astype(int) + 1
    if np.any(a < 0) or np.any(b > meta["shape"]) or np.any(a >= b):
        raise ValueError("Outside of volume")
    result = np.empty(b - a, np.uint8)

    def load(k):
        origin = step * k
        f = fetch(key + "/" + "/".join(map(str, k)))
        data = f.read_bytes()
        if codec:
            data = imagecodecs.blosc_decode(data)
        c = np.frombuffer(data, np.uint8).reshape(step)
        low_corner, r = np.maximum(origin, a), np.minimum(origin + step, b)
        result[tuple(map(slice, low_corner - a, r - a))] = c[
            tuple(map(slice, low_corner - origin, r - origin))
        ]

    parts = itertools.product(
        *[range(v, w + 1) for v, w in zip(a // step, (b - 1) // step)]
    )
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(load, parts))
    return result, a[::-1]


def save_mesh(folder, xyz, ok, step):
    if not ok.any():
        raise ValueError("Surface unsupported at seed. Choose another point.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for k, axis in enumerate("xyz"):
        tifffile.imwrite(
            folder / (axis + ".tif"), np.where(ok, xyz[..., k], -1).astype("<f4")
        )
    good = xyz[ok]
    meta = dict(
        format="tifxyz",
        type="seg",
        uuid=folder.stem,
        scale=[1 / step] * 2,
        bbox=[good.min(0).tolist(), good.max(0).tolist()],
    )
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
