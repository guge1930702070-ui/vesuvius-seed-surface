# MetricPatch | Physically spaced local tifxyz charts

A reader may want to inspect a region where the sampling interval changes across the same sheet. A single change to the scale field leaves local shear and stretch in place. MetricPatch fits a local chart in CT voxel units, exports a resampled tifxyz surface, and gives the fractional parent coordinates for every supported output sample. This lets a reader render a patch at a known physical pitch and move a point of interest back to the parent mesh.

The motivating example is [Haifeng Cheng's comment on Villa issue 3153](https://github.com/ScrollPrize/villa/issues/3153#issuecomment-8119542243) about PHerc0500P2, segment 20250611171318. This contribution starts from **existing surfaces**. It is independent of the seed tracer at the repository root, apart from reused I/O.

![Physical stretch compared on two example patches](stretch.png)

## Try the same two regions

Use Python 3.12 in a fresh environment. Run from this directory. Meshes are downloaded on demand into ./s3 from the [Vesuvius public bucket](https://vesuvius-challenge-open-data.s3.amazonaws.com/). [samples.json](samples.json) gives the exact keys. CT blocks are needed only for optional local previews.

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v test_metric
python run_patch.py 20250611171318-t2 80 128 demo500 --preview
python run_patch.py 20260928183144 112 192 demo1447 --preview
~~~

Open each local.png. The first three panels show fibers at one shared display pitch and contrast. The underlying CT is sampled at one-voxel pitch on each chart, averaging five normal offsets from −2 through +2 voxels. The last panel shows the intersection of the original triangles with one XY slice through the center. All three charts use those same triangles. The slice helps check which sheet the source mesh follows. Inspect other slices before drawing conclusions. CT previews stay on your machine.

For a local isotropic mesh with x.tif, y.tif, z.tif and meta.json, try the following with a complete region. The two indices are zero-based row and column. Size counts cells, so 16 requires 17 × 17 nodes. The default target spacing is four CT voxels. Use a fresh output directory. Bake any external mask into the coordinates with −1 first.

~~~sh
python run_patch.py path/to/input.tifxyz 32 16 out --size 16 --step 4
~~~

* **regular.tifxyz** contains float32 XYZ planes in the original volume frame. Unsupported nodes are −1. The scale in each dimension is 1/step. The parent mesh is unchanged.
* **correspondence.npz** contains parent_col_row indexed by output row and column (−1 outside support), chart_col_row indexed by local input row and column, the source, row_col_size and step. Coordinates in each map are fractional **column, row** pairs. Sample the parent via the same top-left to bottom-right triangle split to preserve the correspondence.

## Method

1. Estimate a local pitch by the median of 3D chord lengths divided by index-space lengths over horizontal and vertical edges and both cell diagonals. Reject missing data, relative steps outside [0.42, 1.85], faces with doubled area below 0.19 pitch², and adjacent normals with dot product below 0.1.
2. Give each node two free chart coordinates. Minimize the sum of squared relative length errors on the same graph, using damped sparse Gauss–Newton steps, backtracking and a positive oriented-area floor. Both diagonals constrain shear. Reject intersecting chart borders. Align the rigid orientation to the source indices.
3. Invert the chart on a regular lattice by barycentric interpolation of both XYZ and parent indices. Use one consistent triangle split. Leave locations outside the tile unsupported.

## Real-data benchmark

~~~sh
python compare.py --dest newresults
python figures.py
~~~

The sweep starts at (0,0) with stride 16 in both directions. It includes every full 16 × 16 cell tile on five public meshes from four scrolls. It omits incomplete end strips. Of 1,338 candidates, 571 had missing coordinates, 96 abrupt steps, one a collapsed face and seven sharp turns. **663 passed**. The non-T2 version of the first segment contributes just one. See [all rejection counts](counts.json) and [all accepted rows](tiles.csv). Tiles may be spatially correlated and the two versions of the first segment can overlap.

For each tile measure the 90th percentile absolute relative error in percent. Each number below is the median of those tile statistics. Smaller is better. The first four numerical error columns compare the 2D chart lengths with original 3D chords at matched vertices. The published scale comes from metadata. The local baseline uses one fitted median pitch per tile. The libigl least-squares conformal map (LSCM) uses the same triangles, pins opposite corners and is rescaled by the median 3D-to-2D edge ratio. LSCM optimizes conformality, while this solver explicitly targets relative lengths.

| Mesh | Passed / total | Published | Local | Scaled LSCM | Fit | Local grid | Fit grid |
|---|---:|---:|---:|---:|---:|---:|---:|
| PHerc0500P2 T2 | 79 / 396 | 31.744 | 5.125 | 0.766 | 0.396 | 4.597 | 0.401 |
| PHerc0500P2 | 1 / 80 | 29.600 | 5.329 | 1.145 | 0.660 | 5.845 | 0.661 |
| PHerc0139 | 347 / 462 | 1.830 | 1.536 | 1.117 | 0.520 | 1.486 | 0.508 |
| PHerc0800 | 10 / 36 | 1.261 | 0.873 | 0.903 | 0.565 | 0.870 | 0.550 |
| PHerc1447 | 226 / 364 | 9.225 | 8.720 | 1.036 | 0.514 | 8.961 | 0.518 |
| **All** | **663 / 1338** | **3.693** | **3.064** | **1.032** | **0.504** | **2.883** | **0.491** |

The **last two columns** test physical spacing in the resampled XYZ grids. Rasterize both charts at one quarter of the same local pitch, then measure valid horizontal and vertical 3D neighbor distances relative to that target. The fit reduced this statistic on 663 of 663 accepted tiles, across 5,331,726 valid fitted neighbor pairs. Chart boundaries change which grid edges exist. See median_n and fit_n in the CSV. The figure uses per-cell maxima for color and tile edge P90 for the labels. The two illustrated patches include an unusually stretched example.

## Scope and attribution

This is a local export for well-supported patches. It does not stitch adjacent charts, add CT resolution or correct a sheet switch in the input. The benchmark measures spacing consistency on the supplied surface. Ink legibility, sheet identity and compatibility in a live VC3D session remain unverified. No whole-scroll or text recovery claim is made.

Data and meshes are credited to the Vesuvius Challenge and contributors, Giorgio Angelotti et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite). See the [data terms](https://scrollprize.org/data). This directory distributes original code under the [MIT license](LICENSE) and only derived measurements and diagrams. Development, testing and writing used OpenAI Codex assistance.
