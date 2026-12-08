import unittest
import numpy as np
from PIL import Image
from theta_pipeline import stitch_seam as ss
from theta_pipeline.geometry import erp_coordinates, rays
from theta_pipeline.stages import rotations


class StitchSeamTests(unittest.TestCase):
    def setUp(self):
        self.rr = [np.asarray(r) for r in rotations()]

    def test_seam_is_the_plus_minus_90_meridians_and_passes_through_poles(self):
        axis = ss.lens_axis(0)
        d = np.array([[1, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], float)
        np.testing.assert_allclose(ss.seam_distance(d, axis), [0, 0, 0, 0, 90, 90], atol=1e-9)
        # ERP longitude of a seam direction is ±90° (column W/4 or 3W/4 of the ERP).
        u, _ = erp_coordinates(d[:2], 400, 200)
        np.testing.assert_allclose(sorted(u), [99.5, 299.5])

    def test_seam_yaw_rotates_the_lens_axis(self):
        axis = ss.lens_axis(90)
        np.testing.assert_allclose(axis, [1, 0, 0], atol=1e-12)
        self.assertAlmostEqual(float(ss.seam_distance(np.array([[0, 0, 1.]]), axis)[0]), 0)

    def test_latitude_is_positive_up(self):
        np.testing.assert_allclose(ss.latitude(np.array([[0, -1, 0], [0, 1, 0], [1, 0, 0.]])), [90, -90, 0])

    def test_pixel_directions_match_the_face_projection_convention(self):
        size = 16
        for r in self.rr:
            expected = rays(size) @ r                    # geometry.project convention
            np.testing.assert_allclose(ss.face_directions(size, r), expected, atol=1e-12)
            K = [[size / 2, 0, size / 2], [0, size / 2, size / 2], [0, 0, 1]]
            np.testing.assert_allclose(ss.pixel_directions(K, r, [[3.5, 7.5]])[0], expected[7, 3], atol=1e-12)

    def test_seam_crosses_horizon_faces_5_and_7_at_their_centre(self):
        axis = ss.lens_axis(0)
        for face, centre in ((4, 90), (5, 0), (6, 90), (7, 0)):
            d = ss.face_directions(17, self.rr[face])[8, 8]
            self.assertAlmostEqual(float(ss.seam_distance(d[None], axis)[0]), centre, places=6)

    def test_ownership_counts_every_direction_once(self):
        size = 24
        axes = np.asarray([x[2] for x in self.rr])
        count = 0
        for i, r in enumerate(self.rr):
            d = ss.face_directions(size, r)
            own = ss.owned(d, r, self.rr)
            count += int(own.sum())
            # an owned direction is closer to this face axis than to any other
            np.testing.assert_array_equal(np.argmax(d[own] @ axes.T, -1), i)
        self.assertLess(count, len(self.rr) * size * size)    # overlaps removed
        self.assertGreater(count, 0)

    def test_bins_include_edges_once(self):
        np.testing.assert_array_equal(ss.bin_index(np.array([0, 4.99, 5, 14.9, 15, 44, 45, 90])),
                                      [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(ss.bin_labels(), ['0–5°', '5–15°', '15–45°', '> 45°'])

    def test_residual_and_render_rows(self):
        errors = np.array([1., 3., 10., 10.])
        distance = np.array([1., 2., 50., 60.])
        rows = ss.residual_rows(errors, distance)
        self.assertEqual(rows[0]['count'], 2)
        self.assertEqual(rows[0]['median_arcmin'], 2.)
        self.assertEqual(rows[1], {'bin': '5–15°', 'count': 0, 'median_arcmin': None, 'p90_arcmin': None})
        self.assertEqual(rows[3]['median_arcmin'], 10.)
        self.assertAlmostEqual(ss.excess(rows, 'median_arcmin'), .2)
        r = ss.render_rows(np.array([.1, .1, 0.]), np.array([.01, .01, 0.]), np.array([1., 2., 80.]))
        self.assertAlmostEqual(r[0]['psnr'], 20.)
        self.assertEqual(r[3]['psnr'], float('inf'))

    def test_render_tables_exclude_zero_weight_and_pool_per_panorama(self):
        size = 8
        r = self.rr[5]                                    # seam through the centre
        reference = np.zeros((size, size, 3), np.uint8)
        render = np.full((size, size, 3), 51, np.uint8)  # error 0.2 everywhere
        weights = np.full((size, size), 255, np.uint8)
        weights[:, :4] = 0
        face = {'panorama_id': 'P', 'reference': reference, 'render': render, 'weights': weights,
                'rotation': r, 'panorama_rotations': [r]}
        tables, sweep = ss.render_tables([face], ss.lens_axis(0))
        self.assertEqual(len(sweep), len(ss.SWEEP_YAWS))
        pixels = sum(x['pixels'] for x in tables['all/all'])
        self.assertEqual(pixels, size * size // 2)
        self.assertEqual(tables['P/all'], tables['all/all'])
        for row in tables['all/all']:
            if row['pixels']:
                self.assertAlmostEqual(row['mean_abs_error'], .2)

    def test_sfm_tables_split_by_set_band_and_depth(self):
        obs = {'set': np.array(['train', 'train', 'validation']), 'panorama': np.array(['A', 'A', 'B']),
               'error': np.array([1., 2., 3.]), 'depth': np.array([1., 5., 9.]),
               'direction': np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.]])}
        tables, split = ss.sfm_tables(obs, ss.lens_axis(0))
        self.assertEqual(split, 5.)
        self.assertEqual(tables['train/all/all'][0]['count'], 1)       # (1,0,0) on the seam
        self.assertEqual(tables['train/all/all'][3]['count'], 1)       # forward axis
        self.assertEqual(tables['train/all/near'][3]['count'], 1)      # depth 5 <= median
        self.assertEqual(sum(r['count'] for r in tables['validation/horizon/all']), 0)  # zenith excluded
        self.assertEqual(tables['validation/all/far'][0]['count'], 1)

    def test_sfm_error_is_angular(self):
        size = 1024
        K = [[size / 2, 0, size / 2], [0, size / 2, size / 2], [0, 0, 1]]
        r = self.rr[4]
        views = {'f': {'T_face_from_panorama': np.eye(4).tolist()}}
        # one point at the face centre and one near the edge, both observed 1 px off
        points = {1: {'xyz': [0., 0., 10.]}, 2: {'xyz': [10. * (900.5 - 512) / 512, 0., 10.]}}
        by_image = {'f': [(1, (513., 512.)), (2, (901.5, 512.))]}
        camera = {'name': 'f', 'panorama_id': 'P', 'K': K, 'world_to_camera': np.eye(4).tolist()}
        obs = ss.sfm_observations({'train': [camera], 'validation': []}, views, by_image, points)
        centre, edge = obs['error']
        self.assertAlmostEqual(centre, np.degrees(np.arctan(1 / 512)) * 60, places=2)    # ≈ 6.7′
        self.assertLess(edge, centre)                       # same pixel offset, smaller angle at the edge
        np.testing.assert_allclose(obs['direction'][0], r[2], atol=1e-2)

    def test_yaw_sweep_finds_a_planted_seam(self):
        rng = np.random.default_rng(0)
        d = rng.normal(size=(20000, 3))
        d[:, 1] *= .3                                         # mostly near the horizon
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        values = 1 + rng.random(len(d))
        values[ss.seam_distance(d, ss.lens_axis(30)) < 5] += 2   # excess along a seam at yaw 30°
        rows = ss.yaw_sweep(d, values, np.median)
        best = max(rows, key=lambda r: r['ratio'])
        self.assertEqual(best['yaw_deg'], 30)
        self.assertEqual(ss.sweep_rank(rows, 30), 1 / len(rows))
        self.assertEqual(ss.sweep_rank(rows, 210), 1 / len(rows))          # same plane
        self.assertGreater(ss.sweep_rank(rows, 120), .5)
        self.assertIn(32.5, [r['yaw_deg'] for r in ss.yaw_sweep(d, values, np.median, 32.5)])

    def test_overlay_marks_seam_on_face_5(self):
        size = 33
        images = [Image.new('RGB', (size, size)) for _ in range(2)]
        strip = np.asarray(ss.seam_overlay(images, [self.rr[4], self.rr[5]], ss.lens_axis(0),
                                           [[size / 2, 0, size / 2], [0, size / 2, size / 2], [0, 0, 1]], width=1.5))
        self.assertEqual(strip.shape, (size, 2 * size, 3))
        self.assertFalse((strip[:, :size] == (255, 0, 255)).all(-1).any())    # face 4: no seam
        self.assertTrue((strip[16, size + 16] == (255, 0, 255)).all())        # face 5 centre


if __name__ == '__main__':
    unittest.main()
