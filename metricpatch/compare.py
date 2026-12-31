"""Compare source pixels, a tile median, libigl LSCM and MetricPatch at matched locations."""

import argparse
import csv
from pathlib import Path
import json
from collections import Counter
import igl
import numpy as np
from metric import fit, frame, length, signed_areas, simple_border, raster
from run_patch import catalog, load


def compare(p, default):
    xy, e, tri, b, dist, step = frame(p)
    i, j = e.T
    warped = fit(p)
    # lscm on exactly the same surface. Fix opposite corners and rescale by median edge ratio.
    pins = np.array([0, len(xy) - 1], np.int64)
    ls, _ = igl.lscm(
        p.astype(float).reshape(-1, 3), tri.astype(np.int64), pins, xy[pins]
    )
    ls *= np.median(dist / length(ls[i] - ls[j]))
    if np.median(signed_areas(ls, tri)) < 0:
        ls[:, 1] *= -1
    if not np.isfinite(ls).all():
        raise RuntimeError("non-finite baseline")
    row = {
        "step": step,
        "lscm_invalid": int(
            (signed_areas(ls, tri) <= 0).any() or not simple_border(ls[b])
        ),
    }
    values = {}
    for name, uv in [
        ("published", xy * default),
        ("median", xy * step),
        ("lscm", ls),
        ("fit", warped),
    ]:
        # Relative change along edges and diagonals. Apart from the fit score, measure
        # physical edge spacing in the *export* by back-projecting actual unit-lattice nodes.
        err = abs(length(uv[i] - uv[j]) / dist - 1)
        row[name] = np.percentile(err, 90) * 100
        values[name] = err
        if name in ("fit", "median"):
            # Independent output lattice at quarter nominal step in both variants.
            xyz, _, _ = raster(p, uv, step / 4)
            valid = xyz[:, :, 0] >= 0
            hd = length(np.diff(xyz, axis=1))[valid[:, 1:] & valid[:, :-1]]
            vd = length(np.diff(xyz, axis=0))[valid[1:] & valid[:-1]]
            row[name + "_grid"] = 100 * np.percentile(
                abs(np.r_[hd, vd] / (step / 4) - 1), 90
            )
            row[name + "_n"] = len(hd) + len(vd)
    return row, values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    rows = []
    counts = {}
    for name in catalog:
        xyz, pitch = load(name)
        counter = Counter()
        for r in range(0, xyz.shape[0] - 16, 16):
            for c in range(0, xyz.shape[1] - 16, 16):
                tile = xyz[r : r + 17, c : c + 17]
                counter["total"] += 1
                try:
                    scores, errs = compare(tile, pitch)
                except ValueError as reason:
                    counter[str(reason)] += 1
                    continue
                counter["accepted"] += 1
                rows.append(dict(id=name, row=r, col=c, **scores))
        counts[name] = dict(counter)
        print(name, counter, flush=True)
    with (args.dest / "tiles.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.dest / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    for name in [*catalog, None]:
        sub = [r for r in rows if name is None or r["id"] == name]
        if not sub:
            continue
        print(
            name,
            len(sub),
            {
                s: round(float(np.median([r[s] for r in sub])), 3)
                for s in [
                    "published",
                    "median",
                    "lscm",
                    "fit",
                    "median_grid",
                    "fit_grid",
                ]
            },
            "fit better",
            sum(r["fit_grid"] < r["median_grid"] for r in sub),
            "lscm invalid",
            sum(r["lscm_invalid"] for r in sub),
            flush=True,
        )


if __name__ == "__main__":
    main()
