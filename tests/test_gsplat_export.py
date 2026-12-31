import unittest
import numpy as np
from theta_pipeline import gsplat_export as ge
from theta_pipeline.geometry import homogeneous
from theta_pipeline.stages import rotations


def gaussians(n=5, allocated_degree=3, seed=0):
    rng = np.random.default_rng(seed)
    rest = (allocated_degree + 1) ** 2 - 1
    return {'means': rng.normal(size=(n, 3)), 'scales': rng.normal(size=(n, 3)) - 3,
            'quats': rng.normal(size=(n, 4)), 'opacities': rng.normal(size=n),
            'sh0': rng.normal(size=(n, 1, 3)), 'shN': rng.normal(size=(n, rest, 3))}


class ExportTests(unittest.TestCase):
    def test_ply_layout_and_values(self):
        g = gaussians()
        data = ge.read_ply(ge.ply_bytes(g['means'], g['scales'], g['quats'], g['opacities'],
                                        g['sh0'], g['shN'], degree=2))
        names = list(data.dtype.names)
        self.assertEqual(names[:9], ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2'])
        self.assertEqual(sum(n.startswith('f_rest_') for n in names), 24)        # degree 2: 8 x 3
        self.assertEqual(names[-8:], ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'])
        np.testing.assert_allclose(data['x'], g['means'][:, 0], rtol=1e-6)
        np.testing.assert_allclose(data['f_dc_1'], g['sh0'][:, 0, 1], rtol=1e-6)
        np.testing.assert_allclose(data['opacity'], g['opacities'], rtol=1e-6)      # logit kept
        np.testing.assert_allclose(data['scale_2'], g['scales'][:, 2], rtol=1e-6)   # log kept
        q = np.stack([data[f'rot_{k}'] for k in range(4)], 1)
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, rtol=1e-6)
        np.testing.assert_allclose(q[:, 0] * np.sign(g['quats'][:, 0]),
                                   np.abs(g['quats'][:, 0]) / np.linalg.norm(g['quats'], axis=1), rtol=1e-5)

    def test_rest_coefficients_are_channel_major_and_truncated_to_active_degree(self):
        g = gaussians(allocated_degree=3)
        data = ge.read_ply(ge.ply_bytes(g['means'], g['scales'], g['quats'], g['opacities'],
                                        g['sh0'], g['shN'], degree=1))
        self.assertEqual(sum(n.startswith('f_rest_') for n in data.dtype.names), 9)
        # f_rest_k: channel k // 3, coefficient k % 3 (R block, then G, then B)
        for k in range(9):
            np.testing.assert_allclose(data[f'f_rest_{k}'], g['shN'][:, k % 3, k // 3], rtol=1e-6)
        zero = ge.read_ply(ge.ply_bytes(g['means'], g['scales'], g['quats'], g['opacities'],
                                        g['sh0'], g['shN'], degree=0))
        self.assertFalse(any(n.startswith('f_rest_') for n in zero.dtype.names))

    def test_refuses_non_finite_and_missing_coefficients(self):
        g = gaussians()
        g['means'][1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            ge.ply_bytes(g['means'], g['scales'], g['quats'], g['opacities'], g['sh0'], g['shN'], 2)
        g = gaussians(allocated_degree=1)
        with self.assertRaisesRegex(ValueError, 'degree 2'):
            ge.ply_bytes(g['means'], g['scales'], g['quats'], g['opacities'], g['sh0'], g['shN'], 2)

    def test_stations_use_horizon_faces_and_panorama_up(self):
        tilt = np.array([[1, 0, 0], [0, np.cos(.2), -np.sin(.2)], [0, np.sin(.2), np.cos(.2)]])
        r = [np.asarray(x) for x in rotations()]
        cameras = []
        for k, (pano, centre) in enumerate((('B', [1., 0, 0]), ('A', [0., 0, 2]))):
            R_pano_from_world = tilt                      # world rotated w.r.t. the panoramas
            for face in (0, 4, 5):
                R = r[face] @ R_pano_from_world           # face from world
                t = -R @ np.asarray(centre)
                cameras.append({'name': f'pano_camera{face}/{pano}.png', 'panorama_id': pano,
                                'world_to_camera': homogeneous(R, t).tolist()})
        points, up = ge.stations(cameras)
        self.assertEqual([p['panorama_id'] for p in points], ['A', 'B'])
        np.testing.assert_allclose(np.asarray(points[0]['camera_to_world'])[:3, 3], [0, 0, 2], atol=1e-12)
        np.testing.assert_allclose(up, -tilt.T @ np.array([0, 1, 0]), atol=1e-12)   # panorama up in world
        with self.assertRaisesRegex(RuntimeError, 'horizon'):
            ge.stations([c for c in cameras if not c['name'].startswith('pano_camera4/')])

    def test_camera_to_world_inverts(self):
        R = np.asarray(rotations()[9])
        T = homogeneous(R, [1., 2, 3])
        np.testing.assert_allclose(ge.camera_to_world(T) @ T, np.eye(4), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
