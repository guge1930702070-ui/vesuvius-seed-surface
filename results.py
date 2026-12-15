"""Render every measured window, including failures. Run after bench.py."""

from pathlib import Path
import csv
import json
import math


def main():
    w, h = 1050, 1640
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#101d2b"/>',
        '<g font-family="DejaVu Sans,Arial,sans-serif">',
    ]

    def note(x, y, s, sz=16, c="#f4f7fa", align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{c}" font-size="{sz}">{s}</text>'
        )

    def line(x, x1, y, color, thick):
        svg.append(
            f'<path d="M{x},{y} H{x1}" stroke="{color}" stroke-width="{thick}"/>'
        )

    def point(x, y, c):
        svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{c}"/>')

    a, b = "#ffc06d", "#51e2c7"

    def u(value):
        return 378 + math.log10(max(0.25, value) / 0.25) * 167

    note(34, 48, "Papyrus surface depth error", 30)
    note(
        34,
        81,
        "Five points per window   /   All reference points before filtering   /   Lower is better",
        18,
        "#bacbd8",
    )
    point(40, 114, a)
    note(55, 120, "Thin-plate spline", 17, a)
    point(260, 114, b)
    note(275, 120, "Orientation integration + band adjustment", 17, b)
    note(1008, 120, "MAE in voxels, log axis", 15, "#bacbd8", "end")
    y = 138
    table = [
        "# Per-window results",
        "",
        "Both methods use the same five control points. Errors use all other eligible reference points in each chart. The final columns compare only points with complete support in the exported mesh. A dash indicates no fully supported reference point.",
        "",
    ]
    wins = 0
    for tag, title in [
        ("cases", "Development"),
        ("holdout", "Additional locations"),
        ("external", "Two additional scrolls"),
    ]:
        with open(tag + "_handles.csv", newline="") as f:
            rows = {(r["case"], r["method"]): r for r in csv.DictReader(f)}
        cases = json.loads(Path(__file__).with_name(tag + ".json").read_text())
        y += 44
        note(34, y, title, 20)
        for tick in [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]:
            note(u(tick), y, str(tick), 14, "#bacbd8", "middle")
            svg.append(
                f'<path d="M{u(tick)},{y + 9} v{28 * len(cases)}" stroke="#29394a"/>'
            )
        note(865, y, "Spline", 15, a, "end")
        note(932, y, "Fused", 15, b, "end")
        note(1012, y, "Kept", 15, "#bacbd8", "end")
        table.extend(
            [
                "## " + title,
                "",
                "Scroll | ID | n | Spline | Fused | Kept | Spline on kept | Fused on kept",
                "---|---|---:|---:|---:|---:|---:|---:",
            ]
        )
        for case in cases:
            y += 28
            k = case["id"]
            ra, rb, cc, cd = [
                rows[k, m]
                for m in ("spline", "fused", "complete_baseline", "complete_fused")
            ]
            x1, x2 = float(ra["MAE"]), float(rb["MAE"])
            wins += x2 < x1
            note(34, y, case["ph"], 15, "#bacbd8")
            note(157, y, k, 15)
            line(u(x1), u(x2), y - 5, "#899ba9", 2)
            point(u(x1), y - 5, a)
            point(u(x2), y - 5, b)
            note(865, y, f"{x1:.2f}", 15, a, "end")
            note(932, y, f"{x2:.2f}", 15, b, "end")
            note(
                1012,
                y,
                f"{int(cd['points']) / int(rb['points']):.0%}",
                15,
                "#bacbd8",
                "end",
            )
            table.append(
                " | ".join(
                    [
                        case["ph"],
                        k,
                        ra["points"],
                        ra["MAE"],
                        rb["MAE"],
                        cd["points"],
                        cc["MAE"].replace("NA", "—"),
                        cd["MAE"].replace("NA", "—"),
                    ]
                )
            )
        y += 9
        table.append("")
    note(
        34,
        y + 48,
        "Kept = share of reference vertices with full interpolation support in the exported chart.",
        17,
        "#bacbd8",
    )
    note(
        34,
        y + 80,
        "The graph includes folded regions and positions where no output survives the mask.",
        17,
        "#bacbd8",
    )
    svg.append("</g></svg>")
    Path("comparison.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
    Path("windows.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("Windows with lower MAE", wins)


if __name__ == "__main__":
    main()
