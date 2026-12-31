import unittest
import tempfile
from pathlib import Path
import numpy as np
from metric import simple_border, fit, raster, frame, signed_areas
from run_patch import load, run, save_mesh


class Check(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[0:9, 0:11]
        self.a = np.stack(
            [10 + 9 * x + 0.4 * x * x, 10 + 12 * y + 0.7 * x, 55 + 0 * x], -1
        )

    def test_plane_and_inverse(self):
        xy, e, tri, _, dist, _ = frame(self.a)
        uv = fit(self.a)
        np.testing.assert_allclose(
            np.linalg.norm(uv[e[:, 0]] - uv[e[:, 1]], axis=1), dist, atol=0.002
        )
        self.assertTrue(np.all(signed_areas(uv, tri) > 0))
        xyz, index, origin = raster(self.a, uv, 3)
        ok = xyz[..., 0] >= 0
        self.assertGreater(ok.sum(), 900)
        self.assertTrue((xyz[~ok] == -1).all())
        self.assertTrue((index[~ok] == -1).all())
        iy, ix = np.nonzero(ok)
        u, v = index[ok].T
        low = np.floor(u)
        np.testing.assert_allclose(
            xyz[ok, 0],
            10 + 9 * u + 0.4 * (low**2 + (u - low) * (2 * low + 1)),
            atol=0.0001,
        )
        np.testing.assert_allclose(xyz[ok, 1], 10 + 12 * v + 0.7 * u, atol=0.0001)

    def test_guards(self):
        for bad in (-1, np.nan, 1000):
            p = self.a.copy()
            p[2, 2] = bad
            with self.assertRaises(ValueError):
                fit(p)
        self.assertFalse(simple_border(np.array([[0, 0], [1, 1], [1, 0], [0, 1.0]])))
        u = fit(self.a)
        with self.assertRaises(ValueError):
            raster(self.a, u[:, ::-1])
        with self.assertRaises(ValueError):
            raster(self.a, u, 0)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            orig = Path(d) / "input.tifxyz"
            dest = Path(d) / "out"
            save_mesh(orig, self.a, np.ones(self.a.shape[:2], bool), 20)
            xyz, idx = run(str(orig), 1, 2, 6, 3.0, dest, False)
            got, step = load(str(dest / "regular.tifxyz"))
            self.assertAlmostEqual(step, 3)
            np.testing.assert_equal(got, xyz)
            ok = xyz[..., 0] >= 0
            self.assertGreaterEqual(float(idx[ok, 0].min()), 1.999)
            np.testing.assert_allclose(load(str(orig))[0], self.a, atol=0.0001)
            with self.assertRaises(FileExistsError):
                run(str(orig), 1, 2, 6, 3.0, dest, False)


if __name__ == "__main__":
    unittest.main()
