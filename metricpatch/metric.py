"""Reparameterize a complete rectangular tifxyz tile. Coordinates in isotropic CT voxels."""

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve


def length(v):
    return np.linalg.norm(v, axis=-1)


def topology(h, w):
    i = np.arange(h * w).reshape(h, w)
    q = np.column_stack(
        [s.ravel() for s in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1])]
    )
    # Both diagonals participate in fitting, only TL-BR is used for rasterization.
    edges = np.vstack(
        [
            np.column_stack((s.ravel(), t.ravel()))
            for s, t in (
                (i[:, :-1], i[:, 1:]),
                (i[:-1], i[1:]),
                (q[:, 0], q[:, 2]),
                (q[:, 1], q[:, 3]),
            )
        ]
    )
    tri = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    border = np.r_[i[0, :-1], i[:-1, -1], i[-1, :0:-1], i[:0:-1, 0]]
    xy = np.indices((h, w))[::-1].reshape(2, -1).T.astype(float)
    return xy, edges, tri, border


def signed_areas(uv, tri):
    a, b, c = uv[tri].transpose(1, 0, 2)
    return cross(b - a, c - a)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def simple_border(p):
    # Conservative. Reject nonadjacent segments that touch as well as crossings.
    q = np.roll(p, -1, axis=0)
    i, j = np.triu_indices(len(p), 2)
    keep = (j - i) < len(p) - 1
    i, j = i[keep], j[keep]
    a, b, c, d = p[i], q[i], p[j], q[j]
    box = (np.maximum(a, b) >= np.minimum(c, d) - 1e-8).all(1) & (
        np.maximum(c, d) >= np.minimum(a, b) - 1e-8
    ).all(1)

    def test(a, b, c, d):
        return cross(b - a, c - a) * cross(b - a, d - a) <= 1e-10

    return not (box & test(a, b, c, d) & test(c, d, a, b)).any()


def frame(points):
    if points.ndim != 3 or points.shape[-1] != 3 or min(points.shape[:2]) < 3:
        raise ValueError("expected H x W x 3")
    if not np.isfinite(points).all() or (points < 0).any():
        raise ValueError("missing")
    xy, edges, tri, border = topology(*points.shape[:2])
    i, j = edges.T
    xyz = points.reshape(-1, 3).astype(float)
    dist = length(xyz[i] - xyz[j])
    pitch = np.median(dist / length(xy[i] - xy[j]))
    if pitch < 1e-6:
        raise ValueError("degenerate")
    ratio = dist / (pitch * length(xy[i] - xy[j]))
    if ratio.min() < 0.42 or ratio.max() > 1.85:
        raise ValueError("abrupt step")
    a, b, c = xyz[tri].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    if np.min(length(normal)) < 0.19 * pitch**2:
        raise ValueError("collapsed face")
    normal /= length(normal)[:, None]
    m = normal.reshape(2, points.shape[0] - 1, points.shape[1] - 1, 3)
    if any(
        (np.sum(u * v, axis=-1) < 0.1).any()
        for u, v in ((m[0], m[1]), (m[0, :, :-1], m[1, :, 1:]), (m[1, :-1], m[0, 1:]))
    ):
        raise ValueError("sharp turn")
    return xy, edges, tri, border, dist, pitch


def fit(points):
    """Solve relative edge stress on a free boundary with a signed-area guard."""
    xy, edges, tri, border, dist, pitch = frame(points)
    i, j = edges.T
    goal = dist / pitch
    uv = xy.copy()
    cols = np.stack((2 * i, 2 * i + 1, 2 * j, 2 * j + 1), 1).ravel()
    rows = np.repeat(np.arange(len(i)), 4)
    reg = eye(uv.size, format="csc") * 0.0002
    for _ in range(12):
        delta = uv[i] - uv[j]
        current = length(delta)
        err = current / goal - 1
        g = delta / (current * goal)[:, None]
        jac = coo_matrix(
            (np.column_stack((g, -g)).ravel(), (rows, cols)), shape=(len(i), uv.size)
        ).tocsr()
        step = spsolve(jac.T @ jac + reg, -jac.T @ err).reshape(-1, 2)
        if np.max(length(step)) < 1e-5:
            break
        for alpha in (1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            updated = uv + alpha * step
            if np.min(signed_areas(updated, tri)) <= 0.08:
                continue
            trial = length(updated[i] - updated[j]) / goal - 1
            if trial @ trial < err @ err:
                uv = updated
                break
        else:
            break
    if not simple_border(uv[border]):
        raise ValueError("overlapping boundary")
    # Fix rotation for consistency with the input chart.
    centered = uv - uv.mean(0)
    u, _, vh = np.linalg.svd(centered.T @ (xy - xy.mean(0)))
    rot = u @ vh
    if np.linalg.det(rot) < 0:
        raise ValueError("reflected fit")
    return (centered @ rot) * pitch


def raster(points, uv, step=4):
    """Inverse map an aligned lattice using the original triangles, never filling holes."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("bad pitch")
    xy, _, tri, border = topology(*points.shape[:2])
    if uv.shape != xy.shape or not np.isfinite(uv).all():
        raise ValueError("UV mismatch")
    if np.any(signed_areas(uv, tri) <= 1e-10) or not simple_border(uv[border]):
        raise ValueError("fold")
    v = (uv - uv.mean(0)) / step
    start = np.floor(v.min(0))
    v = v - start
    size = np.ceil(v.max(0)) + 1
    if np.prod(size) > 4000000:
        raise ValueError("reduce tile size or increase pitch")
    w, h = size.astype(int)
    out = np.full((h, w, 5), -1, dtype=np.float32)
    values = np.column_stack((points.reshape(-1, 3), xy))
    for f in tri:
        p = v[f]
        x, y = np.ceil(p.min(0) - 1e-8).astype(int)
        x1, y1 = np.floor(p.max(0) + 1e-8).astype(int)
        if x1 < x or y1 < y:
            continue
        r, c = np.mgrid[max(y, 0) : min(y1 + 1, h), max(x, 0) : min(x1 + 1, w)]
        a, b, d = p
        v0, v1 = b - a, d - a
        s = np.stack((c, r), -1) - a
        den = cross(v0, v1)
        u = cross(s, v1) / den
        t = cross(v0, s) / den
        weights = np.stack([1 - u - t, u, t], -1)
        k = weights.min(-1) >= -1e-7
        out[r[k], c[k]] = weights[k] @ values[f]
    if not (out[:, :, 3] >= 0).any():
        raise ValueError("empty raster")
    return out[:, :, :3], out[:, :, 3:], -start
