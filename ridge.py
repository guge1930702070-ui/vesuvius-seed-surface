"""Follow one layer from a point in a Vesuvius M7 volume. Public data is fetched on demand."""

import concurrent.futures
import itertools
import json
from pathlib import Path
import time
import urllib.request
import numpy as np
import scipy.ndimage as ndi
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


def frame(block, ctr):
    """Normal from local second moment of edge directions, no other mesh vertices."""
    c = np.rint(ctr[::-1]).astype(int)
    roi = block[tuple(slice(i - 16, i + 17) for i in c)].astype("f")
    g = np.stack(np.gradient(ndi.gaussian_filter(roi, 1.4))[::-1], axis=-1).reshape(
        -1, 3
    )
    n = np.linalg.eigh(g.T @ g)[1][:, -1]
    if n[np.argmax(abs(n))] < 0:
        n = -n
    u = np.cross([0, 0, 1] if abs(n[2]) < 0.9 else [0, 1, 0], n)
    u /= np.linalg.norm(u)
    return np.array([u, np.cross(n, u), n])


def profiles(block, ctr, axes, xy, heights):
    xyz = ctr + xy @ axes[:2]
    pts = xyz[..., None, :] + np.outer(heights, axes[2])
    return ndi.map_coordinates(
        block, np.moveaxis(pts[..., ::-1], -1, 0), order=1, mode="constant", cval=0
    )


def candidates(prof, depth):
    """Convert connected above-half-intensity runs to subvoxel midpoints."""
    on = prof.reshape(-1, prof.shape[-1]) >= 128
    changes = np.diff(on.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    row, lo = np.where(changes == 1)
    _, hi = np.where(changes == -1)
    size = np.bincount(row, minlength=len(on))
    ids = np.arange(len(row)) - (np.cumsum(size) - size)[row]
    out = np.full((len(on), max(1, int(size.max()))), 1e4, np.float32)
    keep = (lo > 0) & (hi < on.shape[1]) & (hi - lo >= 2) & (hi - lo <= 18)
    out[row[keep], ids[keep]] = depth[0] + (lo[keep] + hi[keep] - 1) / 2
    return out.reshape(*prof.shape[:-1], -1)


def closest(cand, guess):
    i = np.argmin(abs(cand - guess[..., None]), axis=-1)
    return np.take_along_axis(cand, i[..., None], axis=-1)[..., 0]


def integrate(prof, grid, depth, step, initial, cand, pins=None):
    """Follow neighbouring sheet orientations even where the target band vanishes."""
    from scipy import sparse
    from scipy.sparse.linalg import factorized

    n = grid.shape[0]
    # Each edge gives one height difference constraint.
    k = np.arange(n * n).reshape(n, n)
    lo = np.r_[k[:-1, :].ravel(), k[:, :-1].ravel()]
    hi = np.r_[k[1:, :].ravel(), k[:, 1:].ravel()]
    edge = sparse.coo_matrix(
        (
            np.tile([-1.0, 1.0], len(lo)),
            (np.repeat(np.arange(len(lo)), 2), np.column_stack([lo, hi]).ravel()),
        ),
        shape=(len(lo), n * n),
    ).tocsc()
    center = n * n // 2
    pin = np.zeros(n * n)
    pin[center] = 5
    lap = edge.T @ edge
    mat = lap + 0.35 * lap @ lap + sparse.diags(pin)
    rhs = np.zeros(n * n)
    if pins is not None:
        # Evaluate the inferred chart at fractional handle positions.
        u, v, h = pins.T
        x, y = u / step + n // 2, v / step + n // 2
        if max(abs(u).max(), abs(v).max()) >= step * (n // 2):
            raise ValueError("Handles outside chart")
        a, b = np.floor(x).astype(int), np.floor(y).astype(int)
        dx, dy = x - a, y - b
        B = sparse.coo_matrix(
            (
                np.r_[(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy],
                (
                    np.tile(np.arange(len(x)), 4),
                    np.r_[
                        b * n + a, b * n + a + 1, (b + 1) * n + a, (b + 1) * n + a + 1
                    ],
                ),
            ),
            shape=(len(x), n * n),
        ).tocsc()
        mat = mat + 20 * B.T @ B
        rhs = 20 * B.T @ h
    solve_eq = factorized(mat.tocsc())
    # Subsampled sheet tensor on a seed-aligned lattice.
    smooth = ndi.gaussian_filter(prof.astype("f") / 255, (0.68, 0.68, 1.6))
    gy, gx, gz = np.gradient(smooth, step / 2, step / 2, 1)
    parts = [
        ndi.gaussian_filter(g * h, (3, 3, 6))[::2, ::2, :].copy()
        for g, h in ((gy, gy), (gy, gx), (gy, gz), (gx, gx), (gx, gz), (gz, gz))
    ]
    y, x = np.indices((n, n))
    z = initial.copy()
    for j in range(6):
        pos = [y, x, np.clip(z - depth[0], 2, len(depth) - 3)]
        a, b, c, d, e, f = (ndi.map_coordinates(p, pos, order=1) for p in parts)
        field = np.stack((a, b, c, b, d, e, c, e, f), axis=-1).reshape(n, n, 3, 3)
        w, v = np.linalg.eigh(field)
        normal = v[..., 2]
        normal = np.where(normal[..., 2:3] < 0, -normal, normal)
        sy, sx = (
            -step * normal[..., i] / np.maximum(normal[..., 2], 0.70) for i in (0, 1)
        )
        delta = np.r_[(sy[:-1] + sy[1:]).ravel(), (sx[:, :-1] + sx[:, 1:]).ravel()] / 2
        if pins is not None:
            # Where all sheet evidence vanishes, follow the sparse interpolant.
            conf = np.clip((w[..., 2] - w[..., 1]) / (w[..., 2] + 0.0001), 0, 1).ravel()
            weight = 0.5 * (conf[lo] + conf[hi])
            delta = weight * delta + (1 - weight) * (edge @ initial.ravel())
        z = solve_eq(edge.T @ delta + rhs).reshape(n, n)
    guided = z.copy()
    for j in range(5):
        med = closest(cand, guided)
        use = abs(med - guided) < 4
        shift = ndi.gaussian_filter(np.where(use, med - guided, 0), 1.3)
        guided += 0.62 * shift
        guided = 0.95 * guided + 0.05 * z
    mid = closest(cand, guided)
    guided += 0.50 * np.where(abs(mid - guided) < 2.8, mid - guided, 0)
    return z, ndi.gaussian_filter(guided, 0.65)


def trace(block, ctr, offsets=None):
    """Grow on a polar grid. Each perimeter exchanges depth and slope between rays."""
    radius, step, limit = 120, 4, 72
    axes = frame(block, ctr)
    pins = None
    if offsets is not None:
        if offsets.shape != (4, 3):
            raise ValueError("Four handles required")
        a, b = offsets[1] - offsets[0], offsets[3] - offsets[2]
        normal = np.cross(a, b)
        if np.linalg.norm(normal) < 1:
            raise ValueError("Degenerate handle geometry")
        normal /= np.linalg.norm(normal)
        u = a / np.linalg.norm(a)
        axes = np.array([u, np.cross(normal, u), normal])
        pins = offsets @ axes.T
    angles = np.arange(256) * np.pi / 128
    unit = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    r = np.arange(0, radius + 2 * step, step)
    coords = r[:, None, None] * unit
    depth = np.arange(-limit, limit + 1)
    cands = candidates(profiles(block, ctr, axes, coords, depth), depth)
    path = np.zeros(coords.shape[:2], dtype="f")
    greedy = path.copy()
    slope = np.zeros(len(unit))
    for j in range(1, len(r)):
        c = cands[j]
        g = closest(c, greedy[j - 1])
        greedy[j] = np.where(abs(g - greedy[j - 1]) <= 5, g, greedy[j - 1])
        w = min(20, max(1, 5 / (r[j] * np.pi / 128)))

        def smooth(a):
            return ndi.gaussian_filter1d(a, w, mode="wrap")

        pred = path[j - 1] + slope
        z = closest(c, pred)
        ok = abs(z - pred) <= 3.75
        # Neighboring rays can carry a short dropout. Use curvature limits
        # so a single distant band cannot pull the ring onto another sheet.
        support = smooth(ok.astype(float))
        correction = smooth(np.where(ok, z - pred, 0)) / np.maximum(support, 0.35)
        prior = 0.75 * pred + 0.25 * smooth(pred) + 0.8 * correction
        mid = closest(c, prior)
        accepted = abs(mid - prior) <= 3
        path[j] = np.where(accepted, 0.65 * mid + 0.35 * prior, prior)
        slope = np.clip(
            smooth(0.55 * slope + 0.45 * (path[j] - path[j - 1])), -3.5, 3.5
        )
    # Sample the disk onto a regular tifxyz grid. The extra ring is padding.
    q = np.arange(-radius, radius + 1, step)
    yy, xx = np.meshgrid(q, q, indexing="ij")
    rr = np.hypot(xx, yy)
    polar = [np.minimum(rr / step, len(r) - 1), np.arctan2(yy, xx) * 128 / np.pi % 256]

    def interp(a):
        return ndi.map_coordinates(a, polar, order=1, mode="grid-wrap")

    grid = np.stack([xx, yy], axis=-1)
    prof = profiles(block, ctr, axes, grid, depth)
    cand = candidates(prof, depth)
    z = interp(path)
    inside = rr <= radius
    for t in range(5):
        pred = ndi.gaussian_filter(z, 1.05)
        mid = closest(cand, pred)
        good = (abs(mid - pred) < 3.2) & inside
        z = np.where(good, 0.65 * mid + 0.35 * pred, pred)
    z = ndi.gaussian_filter(z, 0.72)
    near = closest(cand, np.zeros_like(z))
    near[near > limit] = 0
    yf, xf = np.mgrid[-radius : radius + 1 : 2, -radius : radius + 1 : 2]
    dense = profiles(block, ctr, axes, np.stack((xf, yf), axis=-1), depth)
    extra = {}
    initial = z
    if pins is not None:
        from scipy.interpolate import RBFInterpolator

        pts = np.vstack((pins, np.zeros((1, 3))))
        initial = RBFInterpolator(pts[:, :2], pts[:, 2], kernel="thin_plate_spline")(
            grid.reshape(-1, 2)
        ).reshape(z.shape)
        peak = closest(cand, initial)
        extra = dict(
            spline=initial, snap=np.where(abs(peak - initial) < 5, peak, initial)
        )
    field, guide = integrate(dense, grid, depth, step, initial, cand, pins)
    fused = 0.5 * field + 0.5 * guide
    # One connected disk near the chosen depth, no filling beyond measured bands.
    reliable = inside & (abs(guide - field) < 4) & (abs(fused) < limit - 4)
    reliable &= abs(closest(cand, fused) - fused) < 4.0
    if pins is not None:
        reliable &= abs(initial - fused) < 12
    islands, _ = ndi.label(reliable)
    idx = len(q) // 2
    core = islands[idx - 1 : idx + 2, idx - 1 : idx + 2]
    if np.any(core):
        reliable &= islands == np.bincount(core[core > 0]).argmax()
    else:
        reliable[:] = False
    return (
        axes,
        grid,
        dict(
            plane=np.zeros_like(z),
            nearest=near,
            greedy=interp(greedy),
            rings=z,
            field=field,
            guide=guide,
            fused=fused,
            **extra,
        ),
        reliable,
    )


def xyz_map(seed, axes, grid, z):
    return seed + grid @ axes[:2] + z[..., None] * axes[2]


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


def reference(case, assisted):
    path = case["mesh"]
    gt = np.stack([tifffile.imread(fetch(path + "/" + a + ".tif")) for a in "xyz"], -1)
    i, j = case["ij"]
    handles = (
        gt[[i - 4, i + 4, i, i], [j, j, j - 4, j + 4]].astype(float)
        if assisted
        else None
    )
    return gt, gt[i, j].astype(float), handles


def solve(case, handles=None):
    seed = np.array(case["seed"])
    block, origin = box(case["surface"], seed - 150, seed + 150)
    return trace(block, seed - origin, None if handles is None else handles - seed)
