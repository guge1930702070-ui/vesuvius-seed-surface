"""Render derived per-cell stretch, without any CT or ink data."""

from PIL import Image, ImageDraw, ImageFont
import numpy as np
from run_patch import load
from compare import compare


def main():
    im = Image.new("RGB", (1280, 875), "#f2f5f7")
    d = ImageDraw.Draw(im)
    ink = "#142f43"

    def say(x, y, msg, size, color=ink):
        d.text((x, y), msg, fill=color, font=ImageFont.load_default(size=size))

    say(30, 18, "Local stretch on two released meshes", 32)
    say(
        30,
        64,
        "Each square is one source cell. Color shows the largest absolute length error among its four edges and two diagonals.",
        19,
    )
    for i, title in enumerate(
        ["Published scale", "Local median", "Scaled LSCM", "MetricPatch"]
    ):
        say(182 + 273 * i, 114, title, 23)
    colors = [
        "#106161",
        "#2d958b",
        "#86c6ae",
        "#dedda5",
        "#e9a053",
        "#ce5743",
        "#8c302f",
    ]
    for j, (name, r, c, label) in enumerate(
        [
            ("20250611171318-t2", 80, 128, "500P2 / T2"),
            ("20260928183144", 112, 192, "1447"),
        ]
    ):
        mesh, pitch = load(name)
        row, err = compare(mesh[r : r + 17, c : c + 17], pitch)
        top = 158 + j * 310
        say(28, top + 12, "PHerc.", 18)
        say(28, top + 40, label, 22)
        say(28, top + 96, "Row " + str(r), 17)
        say(28, top + 121, "Col " + str(c), 17)
        say(28, top + 247, "Edge P90", 17)
        for i, part in enumerate(["published", "median", "lscm", "fit"]):
            a, b, u, v = np.split(err[part] * 100, [272, 544, 800])
            h = a.reshape(17, 16)
            g = b.reshape(16, 17)
            per = np.maximum.reduce(
                [
                    h[:-1],
                    h[1:],
                    g[:, :-1],
                    g[:, 1:],
                    u.reshape(16, 16),
                    v.reshape(16, 16),
                ]
            )
            left = 182 + i * 273
            for (y, x), k in np.ndenumerate(np.digitize(per, [0.5, 1, 2, 5, 10, 20])):
                xx = left + x * 15
                yy = top + y * 15
                d.rectangle((xx, yy, xx + 13, yy + 13), fill=colors[k])
            say(left, top + 245, f"{row[part]:.2f}%", 21)
    for i, label in enumerate(
        ["<0.5%", "0.5-1%", "1-2%", "2-5%", "5-10%", "10-20%", "20% or more"]
    ):
        x = 30 + i * 173
        d.rectangle((x, 795, x + 25, 819), fill=colors[i])
        say(x + 34, 797, label, 17)
    say(
        30,
        836,
        "Illustrative tiles, including a heavily stretched 500P2 example. See tiles.csv for all 663 accepted tiles.",
        16,
    )
    im.save("stretch.png")


if __name__ == "__main__":
    main()
