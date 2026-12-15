# Vesuvius Seed Surface

A CPU tool for extracting a **small papyrus surface** from the public M7 recto predictions. Start with one XYZ point. If the patch is difficult, supply two opposing pairs of points on the same sheet to constrain drift. The output is a local tifxyz mesh plus an optional CT comparison you can inspect before investing time in further tracing.

This is experimental geometry work for the [Vesuvius Challenge](https://scrollprize.org/prizes#progress-prizes). No decipherment or ink detection result is claimed.

## Run a real example

Use Python 3.12 in a fresh environment. Run from this folder, with a new output directory for each extraction.

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v test_ridge
python extract.py --case 20251028220955_52 --assisted --preview --output ph800
~~~

Look at `ph800/comparison.png`. The left panel samples a five-point thin-plate spline. The middle panel samples the estimated surface only where supported. Both show the mean of five CT samples along the local normal at identical contrast. The right panel overlays their intersections on the native XY slice through the seed. Orange traces the baseline and mint traces the supported estimate. Check for neighboring sheets, discontinuities and fibre alignment. Black cutouts in the middle panel are deliberate.

For PHerc. 139 use `--case 20250108000000_182`. For a more challenging example with missing evidence use PHerc. 1447, `--case 20260928183144_115`. Omit `--assisted` to run from one seed and see a radial greedy baseline instead.

**Directly from M7 without a reference mesh** on PHerc. 125, volume 20250821151825:

~~~sh
python extract.py --surface PHerc0125/representations/predictions/surfaces/20250821151825-surface-20260413222639-surface-m7-L0-th0.2.zarr/0 --seed 5285 4130 10468 --ct PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0 --preview --output ph125
~~~

This example kept 1,857 of 2,821 candidate grid nodes. It demonstrates extraction with no mesh input. Its accuracy is unknown. The preview is for local inspection. Public CT and mesh files stay out of this repository.

## Use your own points

Pass `--surface` with a Vesuvius open-data bucket key ending in `.zarr/0` and `--seed X Y Z` in level-zero voxels. Optionally supply `--handles x1 y1 z1 x2 y2 z2 x3 y3 z3 x4 y4 z4`. Pick the first pair across the seed along one tangent direction and the second pair across the other. Aim for about 80 voxels from the seed. All five points must be on the same sheet. Their ordering determines chart orientation. Verify the surface side before using a signed layer offset.

* `patch.tifxyz/` contains float32 x/y/z TIFFs and meta.json. The 61 × 61 chart has four-voxel spacing in a local tangent plane. Unsupported nodes are −1 in all coordinates. The chart is a local graph with variable intrinsic scale. It is not an isometric full-scroll flattening.
* `diagnostics.npz` holds the local frame, seed, XY grid, candidate heights and support mask. Heights are along the frame's third axis. Only the masked mesh is intended for export.
* The reader fetches just the needed Zarr v2 chunks into `./s3`. It supports slash-delimited C-order uint8 raw or Blosc data. A missing object raises an error. Plan for tens of MB per window with CT and several hundred MB for the full benchmark. The first run requires internet access. No GPU, model training, API key or cloud account is required.

## Method

1. Estimate a tangent frame from a 33³-voxel structure tensor near the seed, or from the two handle pairs. Sample the M7 mask along local normal lines over ±72 voxels.
2. Find contiguous predicted bands. In one-seed mode propagate a local height and slope on 256 rays, sharing evidence between neighboring rays. In assisted mode initialize from a thin-plate spline through the five points.
3. Form a smoothed 3D gradient tensor on a denser two-voxel grid. Estimate local slopes from the dominant eigenvector. Integrate those slopes by a sparse least-squares solve with a Laplacian penalty and sub-grid point constraints. Re-evaluate at the updated surface six times. In assisted mode low orientation coherence moves the slope target back toward the spline.
4. Apply bounded, spatially smoothed corrections toward nearby band centers. Average this result with the orientation-only field. Retain a connected component near the seed with local support, bounded field disagreement and limited displacement. The mask is a heuristic. A supported point can still lie on the wrong sheet.

## Evidence on real scrolls

Five-point mode removes the supplied center and four handles from scoring. Absolute depth error is measured in level-zero voxels against released tifxyz vertices, along the same local normal for both methods. The values below include **all** scored points, even where the mask would abstain. The last two columns compare exactly the same subset where every contributing interpolation node is supported.

| Locations | Points | Spline MAE | Fused MAE | Fully supported | Spline MAE there | Fused MAE there |
|---|---:|---:|---:|---:|---:|---:|
| Development, 14 | 1,402 | 3.026 | 1.104 | 1,185 | 2.634 | 1.130 |
| Further locations, 21 | 2,194 | 7.195 | 6.066 | 1,462 | 2.673 | 1.217 |
| Additional scrolls, 9 | 915 | 3.319 | 1.635 | 422 | 2.649 | 1.271 |

The first two sets use PHerc. 139, 800 and 1447. Failures in the second set informed the addition of handles. The third set uses PHerc. 814 and 500P2, outside that development group. On those nine windows the mean error fell by 50.7% versus a spline, with full support at only 46.1% of reference locations. Orientation alone had a slightly better mean error of 1.527, while the fused estimate reduced the share over six voxels from 1.42% to 0.77%. Six of 44 windows had zero fully supported reference points.

**One seed only.** Mean error against a radial greedy tracker was 1.395 vs 2.135 on the first set, 8.473 vs 8.467 on the second and 2.523 vs 3.978 on the third. There is no universal gain. The two modes use different frames and scored points.

[All 44 windows, including failures](windows.md)

![Per-window error and coverage](comparison.svg)

## Reproduce the comparisons

~~~sh
python bench.py
python results.py
~~~

The first command writes six CSVs with mean, median, 95th percentile, counts and the fraction of absolute depth errors over six voxels. The second regenerates the graph and table in the current directory. Manifests record the public keys and seed indices. Scoring uses a 19 × 19 reference neighborhood within projected radius 116. Four handles are sampled at grid offsets ±4 on either axis. Full support requires valid nodes at all nonzero bilinear weights. No reference depths beyond the stated controls enter the solver.

**Limits.** Nearby windows and segments can overlap. The released meshes are reference surfaces, not independent physical ground truth. The samples are small and nonrandom. Sharp folds in PHerc. 1447 can project multiple depths onto one location, outside the local graph assumption. Do not infer text quality, a sheet-switch probability, or superiority to GrowPatch or any production pipeline from these tests. Inspect the CT before using output. Round-trip TIFF checks were performed in Python. VC3D import and downstream ink inference remain unverified.

## Attribution

Data, public M7 predictions and reference meshes from the Vesuvius Challenge and its contributors. See Giorgio Angelotti et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite). Follow the [data terms](https://scrollprize.org/data) for the relevant artifacts. This repository distributes no scan volumes or ink maps. The MIT license applies to the original software. Development, testing and writing used OpenAI Codex assistance.
