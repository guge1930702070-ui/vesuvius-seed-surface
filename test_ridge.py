"""Small offline regression tests. No data download."""

from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
import tifffile
from ridge import trace, candidates, xyz_map, save_mesh


class Tests(unittest.TestCase):
    def test_half_open_and_clipped_bands(self):
        samples = np.array([[255, 255, 0, 255, 255, 255, 0, 0, 255], [0] * 9])
        p = candidates(samples, np.arange(-4, 5))
        np.testing.assert_equal(p[0][p[0] < 100], [0.0])
        self.assertGreater(p[1, 0], 100)

    def test_flat_supported_export(self):
        b = np.zeros((303, 303, 303), dtype=np.uint8)
        b[150:153] = 255
        b[164:167] = 255
        seed = np.full(3, 151.0)
        f, g, m, ok = trace(b, seed)
        xyz = xyz_map(seed, f, g, m["fused"])
        self.assertGreater(ok.sum(), 2700)
        self.assertLess(np.max(abs(xyz[ok][:, 2] - 151)), 0.15)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "plane.tifxyz"
            save_mesh(p, xyz, ok, 4)
            self.assertEqual(
                json.loads((p / "meta.json").read_text())["scale"], [0.25, 0.25]
            )
            for i, axis in enumerate("xyz"):
                a = tifffile.imread(p / (axis + ".tif"))
                self.assertTrue(np.all(a[~ok] == -1))
                np.testing.assert_allclose(a[ok], xyz[..., i][ok], atol=1e-4)

    def test_no_evidence(self):
        b = np.zeros((303, 303, 303), dtype=np.uint8)
        _, _, _, ok = trace(b, np.full(3, 151.0))
        self.assertFalse(ok.any())


if __name__ == "__main__":
    unittest.main()
