"""Local CT comparison, same 3D tile and display scale for all renderings."""

from PIL import Image, ImageDraw, ImageFont
import numpy as np
from scipy.ndimage import map_coordinates
from metric import raster, topology
from source_io import box


def draw(ct, tile, maps, dest):
    # Sample first, then use a shared window on CT intensity.
    pts = tile.reshape(-1, 3)
    lo = pts.min(0) - 5
    hi = pts.max(0) + 5
    if np.prod(hi - lo) > 90000000:
        raise ValueError("use a smaller tile for CT")
    vol, origin = box(ct, lo, hi)

    def sample(g):
        return map_coordinates(
            vol, np.moveaxis((g - origin)[..., ::-1], -1, 0), order=1, output=float
        )

    views = []
    for uv in maps:
        g, idx, _ = raster(tile, uv, 1.0)
        valid = idx[:, :, 0] >= 0
        use = (
            valid[1:-1, 1:-1]
            & valid[2:, 1:-1]
            & valid[:-2, 1:-1]
            & valid[1:-1, :-2]
            & valid[1:-1, 2:]
        )
        normal = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0))
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
        value = sum(sample(g + i * normal) for i in range(-2, 3)) / 5
        views.append(np.where(np.pad(use, 1), value, np.nan))
    low, high = np.percentile(
        np.concatenate([v[np.isfinite(v)] for v in views]), [1, 99]
    )

    def gray(v, floor, h):
        return Image.fromarray(
            np.uint8(
                np.nan_to_num(
                    np.clip((v - floor) * 255 / max(1, h - floor), 0, 255), nan=12
                )
            )
        ).convert("RGB")

    ims = [gray(v, low, high) for v in views]
    # XY trace of the original triangles. All three parameterizations share them.
    z = int(round(tile[tile.shape[0] // 2, tile.shape[1] // 2, 2] - origin[2]))
    raw = vol[z]
    xy = gray(raw, *np.percentile(raw, [1, 99]))
    d = ImageDraw.Draw(xy)
    tri = topology(*tile.shape[:2])[2]
    for f in tri:
        hits = []
        for a, b in zip(pts[f] - origin, pts[np.roll(f, 1)] - origin):
            if (a[2] > z) != (b[2] > z):
                hits.append(tuple((a + (b - a) * ((z - a[2]) / (b[2] - a[2])))[:2]))
        if len(hits) == 2:
            d.line(hits, fill="#2effaa", width=1)
    canvas = Image.new("RGB", (1632, 494), "#102635")
    pen = ImageDraw.Draw(canvas)
    names = [
        "Published scale",
        "Local median",
        "MetricPatch",
        "Shared XY / z=" + str(z + int(origin[2])),
    ]
    s = 384 / max(max(im.size) for im in ims)
    for j, im in enumerate(ims + [xy]):
        scale = s if j < 3 else 384 / max(im.size)
        im = im.resize(
            tuple(max(1, round(i * scale)) for i in im.size), Image.Resampling.BICUBIC
        )
        pen.text(
            (16 + j * 408, 14),
            names[j],
            font=ImageFont.load_default(size=22),
            fill="#90f5d0" if j == 2 else "white",
        )
        canvas.paste(im, (204 + j * 408 - im.width // 2, 248 - im.height // 2))
    pen.text(
        (16, 458),
        ct.split("/")[0]
        + "    |    left three: identical voxel display pitch and contrast, normal offsets -2 to +2    |    XY fitted to panel",
        font=ImageFont.load_default(size=17),
        fill="white",
    )
    canvas.save(dest)
