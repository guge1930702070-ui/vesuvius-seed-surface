"""Score frozen seed points against other vertices on published surfaces."""

from pathlib import Path
import json
import numpy as np
from scipy import ndimage as ndi
from ridge import solve, reference
import csv


def test(case, assisted=False):
    gt, seed, handles = reference(case, assisted)
    # Only the seed and, in assisted mode, the four handles enter trace().
    i, j = case["ij"]
    case = dict(case, seed=seed)
    axes, grid, heights, ok = solve(case, handles)
    ref = gt[i - 9 : i + 10, j - 9 : j + 10].reshape(-1, 3)
    if assisted:
        for h in handles:
            ref = ref[np.linalg.norm(ref - h, axis=1) > 1]
        heights = {
            k: v
            for k, v in heights.items()
            if k in ("spline", "snap", "field", "fused")
        }
    points = (ref - seed) @ axes.T
    uv = points[:, :2]
    mask = (
        (np.linalg.norm(uv, axis=1) <= 116)
        & (np.linalg.norm(ref - seed, axis=1) > 1)
        & (ref[:, 0] >= 0)
    )
    xx, yy, expected = points[mask].T
    idx = [(yy + 120) / 4, (xx + 120) / 4]
    sel = ndi.map_coordinates(ok.astype(float), idx, order=1) >= 0.75
    rows = {}
    for k, z in heights.items():
        rows[k] = abs(ndi.map_coordinates(z, idx, order=1) - expected)
    rows["supported"] = sel
    rows["complete"] = ndi.map_coordinates(ok.astype(float), idx, order=1) >= 1 - 1e-9
    return rows


def benchmark(tag, assisted=False):
    tab = []
    for case in json.loads(Path(__file__).with_name(tag + ".json").read_text()):
        err = test(case, assisted)
        tab.append((case, err))
    methods = [k for k in tab[0][1] if k not in ("complete", "supported")]

    def report(name, rows):
        D = {
            k: np.concatenate([row[k] for c, row in rows])
            for k in methods + ["supported", "complete"]
        }
        for k in methods + ["supported_fused", "complete_fused", "complete_baseline"]:
            if k == "supported_fused":
                v = D["fused"][D["supported"]]
            elif k == "complete_fused":
                v = D["fused"][D["complete"]]
            elif k == "complete_baseline":
                v = D["spline" if assisted else "greedy"][D["complete"]]
            else:
                v = D[k]
            yield [name, k, len(v)] + (
                [
                    round(x, 5)
                    for x in (
                        v.mean(),
                        np.median(v),
                        np.percentile(v, 95),
                        np.mean(v > 6),
                    )
                ]
                if len(v)
                else ["NA"] * 4
            )

    if assisted:
        tag += "_handles"
    with open(tag + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["case", "method", "points", "MAE", "median", "p95", "fraction_over_6"]
        )
        for c, e in tab:
            w.writerows(report(c["id"], [(c, e)]))
        for ph in sorted(set(c["ph"] for c, e in tab)):
            w.writerows(report(ph, [(c, e) for c, e in tab if c["ph"] == ph]))
        for row in report("pooled", tab):
            print(tag, *row, flush=True)
            w.writerow(row)


if __name__ == "__main__":
    for tag in ("cases", "holdout", "external"):
        benchmark(tag)
        benchmark(tag, True)
