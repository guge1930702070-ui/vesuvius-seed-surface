"""Single-seed and four-handle modes. Optional raw CT comparison stays local."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont
from ridge import box, reference, solve, xyz_map, save_mesh


def preview(case, axes, grid, maps, ok, path):
    """Left to right: identical contrast, five-voxel normal slab, XY through seed."""
    seed = np.array(case["seed"])
    ct, origin = box(case["ct"], seed - 132, seed + 132)
    local = seed - origin

    def sample(x):
        return ndi.map_coordinates(ct, np.moveaxis(x[..., ::-1], -1, 0), order=1)

    q = np.arange(-120, 121)
    y, x = np.meshgrid(q, q, indexing="ij")
    ix = np.array([y + 120, x + 120]) / 4
    rc = np.stack([x, y], -1)
    disk = np.hypot(x, y) < 116

    def mapping(key):
        z = ndi.map_coordinates(maps[key], ix, order=1)
        return local + rc @ axes[:2] + z[..., None] * axes[2]

    def render(p):
        normal = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
        normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=-1, keepdims=True))
        return np.mean([sample(p + i * normal) for i in range(-2, 3)], axis=0)

    base = "spline" if "spline" in maps else "greedy"
    a, b = mapping(base), mapping("fused")
    valid = ndi.map_coordinates(ok.astype(float), ix, order=1) > 0.99999
    raw1, raw2 = render(a), render(b)
    lo, hi = np.percentile(np.r_[raw1[disk], raw2[disk]], [1, 99])

    def image(v, mask):
        return Image.fromarray(
            np.where(
                mask, np.clip((v - lo) * 255 / max(hi - lo, 1), 0, 255), 21
            ).astype("uint8")
        ).convert("RGB")

    cross = sample(local + np.stack([x, y, 0 * x], -1))
    lo2, hi2 = np.percentile(cross, [1, 99.7])
    xy = Image.fromarray(
        np.clip((cross - lo2) * 255 / max(hi2 - lo2, 1), 0, 255).astype("uint8")
    ).convert("RGB")
    for p, color, mask in [
        (a, (255, 170, 52), disk),
        (b, (56, 240, 201), disk & valid),
    ]:
        # Intersect the dense height chart with the native XY plane.
        for axis in [0, 1]:
            u, v = np.moveaxis(p, axis, 0)[:-1], np.moveaxis(p, axis, 0)[1:]
            mm = np.moveaxis(mask, axis, 0)
            take = ((u[..., 2] > local[2]) != (v[..., 2] > local[2])) & mm[1:] & mm[:-1]
            u, v = u[take], v[take]
            t = (local[2] - u[:, 2]) / (v[:, 2] - u[:, 2])
            pts = np.rint(u + (v - u) * t[:, None] - local + 120).astype(int)
            for col, row, _ in pts:
                if 0 <= row < 241 and 0 <= col < 241:
                    xy.putpixel((int(col), int(row)), color)
    sheet = Image.new("RGB", (1540, 596), "#101e29")
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (22, 12),
        case.get("ph", "Local")
        + "   /   "
        + case.get("id", "user seed")
        + "     |     241 x 241 voxel field     |     local CT inspection",
        fill="white",
        font=ImageFont.load_default(size=20),
    )
    for i, (label, im, col) in enumerate(
        [
            (base + "  /  5-sample mean", image(raw1, disk), "#ffaa34"),
            ("fused  /  supported cells", image(raw2, disk & valid), "#38f0c9"),
            ("native XY  /  same depth as seed", xy, "#efefef"),
        ]
    ):
        draw.text(
            (22 + 506 * i, 54), label, fill=col, font=ImageFont.load_default(size=18)
        )
        sheet.paste(im.resize((482, 482), Image.Resampling.NEAREST), (22 + 506 * i, 92))
    sheet.save(path)


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    src = cli.add_mutually_exclusive_group(required=True)
    src.add_argument("--case", help="example ID from the JSON manifests")
    src.add_argument("--surface", help="public M7 Zarr level key ending in /0")
    cli.add_argument("--seed", nargs=3, type=float, metavar=("X", "Y", "Z"))
    cli.add_argument(
        "--handles",
        nargs=12,
        type=float,
        help="Two opposite pairs of XYZ points around the seed",
    )
    cli.add_argument(
        "--assisted", action="store_true", help="use four more points of an example"
    )
    cli.add_argument("--ct", help="matching CT Zarr level key ending in /0")
    cli.add_argument("--preview", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.case:
        if args.seed or args.handles or args.ct:
            cli.error("Use --surface for custom data.")
        allcases = [
            c
            for tag in ("cases", "holdout", "external")
            for c in json.loads(Path(__file__).with_name(tag + ".json").read_text())
        ]
        case = next((c for c in allcases if c["id"] == args.case), None)
        if case is None:
            cli.error("Unknown case")
        _, seed, handles = reference(case, args.assisted)
        case["seed"] = seed
    else:
        if args.seed is None or args.assisted:
            cli.error("Provide --seed and optionally --handles")
        seed = np.array(args.seed)
        handles = np.array(args.handles).reshape(4, 3) if args.handles else None
        case = dict(seed=seed, surface=args.surface, ct=args.ct)
    if args.preview and not case.get("ct"):
        cli.error("No CT path available")
    folder = args.output
    if folder.exists():
        cli.error("Choose a fresh output directory")
    axes, grid, maps, ok = solve(case, handles)
    if not ok.any():
        cli.error("No supported surface near seed. Check the seed and volume.")
    folder.mkdir(parents=True)
    save_mesh(folder / "patch.tifxyz", xyz_map(seed, axes, grid, maps["fused"]), ok, 4)
    np.savez_compressed(
        folder / "diagnostics.npz",
        axes=axes,
        grid=grid,
        seed=seed,
        supported=ok,
        **maps,
    )
    print(
        int(ok.sum()),
        "supported nodes out of",
        int((np.linalg.norm(grid, axis=-1) <= 120).sum()),
        "in disk",
    )
    if args.preview:
        preview(case, axes, grid, maps, ok, folder / "comparison.png")


if __name__ == "__main__":
    run()
