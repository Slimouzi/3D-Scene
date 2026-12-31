import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from theta_pipeline import stages
from theta_pipeline.segmentation import LABELS, POLICY, PROMPTS
from theta_pipeline.segmentation import __main__ as gpu
from theta_pipeline.segmentation import fusion
from theta_pipeline.segmentation.environment import pins, qualify
from theta_pipeline.segmentation.faces import coverage, segmentation_faces
from theta_pipeline.segmentation.provenance import code_digests
from theta_pipeline.segmentation.sam3_segmenter import SAM3Segmenter
from theta_pipeline.storage import Run, read, write

WIDTH = 512
GLASS = ((20, 60), (-15, 15))     # longitude, latitude (down positive) in degrees
MIRROR = ((-60, -30), (-10, 20))


def erp_pixels(region):
    (lon0, lon1), (lat0, lat1) = region
    u = lambda lon: int((lon / 360 + .5) * WIDTH)
    v = lambda lat: int((lat / 180 + .5) * WIDTH // 2)
    return slice(v(lat0), v(lat1)), slice(u(lon0), u(lon1))


class FakeSegmenter:
    """Window on blue pixels, mirror on red ones, floor and wall on mid-grey pixels (lower and
    upper half of the face), plus masks the policy must reject. Never answers 'furniture'."""

    def __init__(self, mode='normal'):
        self.mode, self.reported = mode, False

    def segment(self, image, prompts):
        if self.mode == 'fail':
            raise RuntimeError('CUDA out of memory')
        a = np.asarray(image).astype(int)
        out = {p: [] for p in prompts}
        blue = (a[..., 2] > 200) & (a[..., 0] < 80)
        red = (a[..., 0] > 200) & (a[..., 2] < 80)
        if blue.any() and not (self.mode == 'single' and self.reported):
            out['window'].append((blue, .9))
            self.reported = True
        if red.any() and self.mode != 'single':
            out['mirror'].append((red, .8))
        grey = (np.abs(a - 128) <= 2).all(-1)
        half = np.arange(a.shape[0])[:, None] >= a.shape[0] // 2
        for prompt, region in (('floor', grey & half), ('wall', grey & ~half)):
            if region.any():
                out[prompt].append((region, .8))
        tiny = np.zeros(a.shape[:2], bool)
        tiny[a.shape[0] // 2, a.shape[1] // 2] = True
        edge = np.zeros(a.shape[:2], bool)
        edge[:2] = True
        out['tripod'].append((tiny, .7))
        out['person'].append((edge, .7))
        return out


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'input').mkdir()
        for name in ('a', 'b'):
            erp = np.full((WIDTH // 2, WIDTH, 3), 128, np.uint8)
            erp[erp_pixels(GLASS)] = (0, 0, 255)
            erp[erp_pixels(MIRROR)] = (255, 0, 0)
            erp[-1, -1] = ord(name)  # distinct content: the audit rejects duplicates
            Image.fromarray(erp).save(self.root / f'input/{name}.png')
        self.config = self.root / 'config.json'
        write(self.config, {'schema_version': 1, 'kind': 'diagnostic', 'input': 'input',
            'output': 'runs', 'erp_width': WIDTH, 'num_threads': 1, 'seed': 0,
            'max_features': 128, 'mapping_max_seconds': 10, 'masks': {},
            'auto_mask_backend': 'sam3'})
        self.provenance = {'model': 'facebook/sam3', 'checkpoint_sha256': 'f' * 64,
                           'git_commit': 'test', 'code_sha256': code_digests(),
                           'environment': {'qualified': True}}

    def prepared(self, run):
        run.stage('audit', stages.audit)
        run.stage('prepare', stages.prepare, requires=('audit',))
        run.stage('seg_faces', stages.seg_faces, requires=('prepare',))
        return read(run.path / 'segmentation/faces.json')

    def segment(self, run, faces, pano, mode='normal'):
        return gpu.segment_panorama(run.path, faces, pano, FakeSegmenter(mode), self.provenance)

    def test_faces_overlap_and_cover_zenith_nadir(self):
        faces = segmentation_faces(stages.rotations())
        stats = coverage([f['rotation'] for f in faces], WIDTH // 4)
        self.assertGreaterEqual(stats['min_face_overlap_fraction'], .2)
        self.assertGreaterEqual(stats['min_projections_per_direction'], 2)
        axes = np.array([np.asarray(f['rotation'])[2] for f in faces])
        self.assertTrue((axes[:, 1] < -.9).any() and (axes[:, 1] > .9).any())
        sfm = [f for f in faces if f['role'] == 'sfm']
        for f, r in zip(sfm, stages.rotations()):
            np.testing.assert_allclose(f['rotation'], r)

    def test_sfm_faces_are_reused(self):
        with Run(self.config, 'reuse').locked() as run:
            faces = self.prepared(run)
            entry = faces['panoramas']['a']['faces']
            self.assertEqual(entry['sfm00']['image'], 'prepare/images/pano_camera0/a.png')
            self.assertTrue(entry['pole00']['image'].startswith('segmentation/faces/'))

    def test_trial_then_all_panoramas(self):
        with Run(self.config, 'full').locked() as run:
            faces = self.prepared(run)
            self.assertEqual(faces['trial_panorama'], 'a')
            with self.assertRaisesRegex(RuntimeError, 'seg_trial'):
                gpu.select(run.path, run.state, faces)
            with self.assertRaisesRegex(RuntimeError, 'not the run trial'):
                gpu.select(run.path, run.state, faces, trial='b')
            self.assertEqual(self.segment(run, faces, 'a'), 'OK')
            run.stage('seg_trial', stages.seg_trial, requires=('seg_faces',))
            gate = read(run.path / 'segmentation/trial/trial_gate.json')
            self.assertEqual(gate['decision'], 'PASS', gate['gates'])
            self.assertTrue((run.path / 'segmentation/trial/semantic_masks.json').is_file())
            self.assertEqual(gpu.select(run.path, run.state, faces), ['a', 'b'])
            self.segment(run, faces, 'b')
            run.stage('auto_mask', stages.auto_mask, requires=('seg_trial',))

            masks = read(run.path / 'semantic_masks.json')
            self.assertEqual(masks['status'], 'ACCEPTED')
            self.assertTrue(masks['accepted_masks'])
            self.assertEqual(masks['multiview_panoramas'], {'glass': ['a', 'b'], 'mirror': ['a', 'b']})
            self.assertEqual(set(masks['masks'][0]), {'image_id', 'face_id', 'prompt', 'mask_path',
                'score', 'area_fraction', 'model', 'checkpoint_sha256', 'git_commit'})
            for name in ('mask_consistency.json', 'mask_provenance.json',
                         'navigation_constraints.json', 'semantic_masks_preview/a.jpg'):
                self.assertTrue((run.path / name).is_file(), name)
            consistency = read(run.path / 'mask_consistency.json')['panoramas']['a']
            rejected = {r['reason'] for r in consistency['rejected_masks']}
            self.assertEqual(rejected, {'too_small', 'outside_image'})
            self.assertTrue(all(c['result'] == 'PASS' for c in consistency['checks']))
            self.assertGreater(consistency['metrics']['groups']['glass']['pairwise_iou'], .5)

            artifacts = masks['panoramas'][0]['artifacts']
            geometry = np.asarray(Image.open(run.path / artifacts['geometry_mask']))
            appearance = np.asarray(Image.open(run.path / artifacts['appearance_mask']))
            unknown = np.asarray(Image.open(run.path / artifacts['unknown_mask']))
            labels = np.asarray(Image.open(run.path / artifacts['labels']))
            self.assertEqual(geometry.shape, (WIDTH // 2, WIDTH))
            rows, cols = erp_pixels(GLASS)
            center = ((rows.start + rows.stop) // 2, (cols.start + cols.stop) // 2)
            self.assertEqual(labels[center], LABELS['glass'])
            self.assertEqual(geometry[center], 0)
            self.assertEqual(appearance[center], POLICY['appearance_weight_reflective'])
            self.assertEqual(unknown[center], 0)
            self.assertEqual(geometry[5, 5], 255)
            self.assertEqual(geometry[-5, 5], 255)

            gates = stages.semantic_gates(run, masks, {'input_panoramas': 2})
            self.assertEqual({g['result'] for g in gates}, {'PASS'})
            navigation = read(run.path / 'navigation_constraints.json')
            self.assertEqual(navigation['status'], 'advisory')
            self.assertFalse(navigation['navigation_validated'])

        # New SfM experiment: geometry masks come from the ACCEPTED semantic run.
        config = json.loads(self.config.read_text())
        config['semantic_run'] = 'full'
        masked_config = self.root / 'masked.json'
        write(masked_config, config)
        with Run(masked_config, 'masked').locked() as run:
            self.assertEqual(run.mask_paths['a']['geometry'],
                             (self.root / 'runs/full/segmentation/fused/a/geometry_mask.png').resolve())
            run.stage('audit', stages.audit)
            run.stage('auto_mask', stages.auto_mask, requires=('audit',))
            run.stage('prepare', stages.prepare, requires=('audit',))
            self.assertEqual(read(run.path / 'semantic_masks.json')['status'], 'ACCEPTED')
            excluded = [np.asarray(Image.open(p)).min() for p in
                        (run.path / 'prepare/masks/geometry').rglob('*.png')]
            self.assertIn(0, excluded)

    def test_single_projection_glass_is_unknown_never_accepted(self):
        with Run(self.config, 'single').locked() as run:
            faces = self.prepared(run)
            self.segment(run, faces, 'a', mode='single')
            run.stage('seg_trial', stages.seg_trial, requires=('seg_faces',))
            gate = read(run.path / 'segmentation/trial/trial_gate.json')
            self.assertNotEqual(gate['decision'], 'PASS')
            self.assertEqual(gate['metrics']['groups']['glass']['validated_fraction'], 0)
            self.assertGreater(gate['metrics']['groups']['unknown_glass']['fraction'], 0)
            labels = np.asarray(Image.open(run.path / 'segmentation/trial/a/labels.png'))
            unknown = np.asarray(Image.open(run.path / 'segmentation/trial/a/unknown_mask.png'))
            geometry = np.asarray(Image.open(run.path / 'segmentation/trial/a/geometry_mask.png'))
            glassy = labels == LABELS['unknown_glass']
            self.assertTrue(glassy.any())
            self.assertFalse((labels == LABELS['glass']).any())
            self.assertTrue((unknown[glassy] == 255).all())
            # Unvalidated isolated candidates keep their texture for SfM...
            self.assertTrue((geometry[glassy] == 255).all())
            # ...but are blocked for navigation.
            navigation = read(run.path / 'segmentation/trial/navigation_constraints.json')
            self.assertIn('unknown_glass', navigation['blocked_unknown_labels'])
            with self.assertRaisesRegex(RuntimeError, 'refused'):
                gpu.select(run.path, run.state, faces)

    def test_failed_inference_produces_no_default_mask(self):
        with Run(self.config, 'failed').locked() as run:
            faces = self.prepared(run)
            self.assertEqual(self.segment(run, faces, 'a', mode='fail'), 'FAILED')
            run.stage('seg_trial', stages.seg_trial, requires=('seg_faces',))
            gate = read(run.path / 'segmentation/trial/trial_gate.json')
            self.assertEqual(gate['decision'], 'FAIL')
            self.assertFalse((run.path / 'segmentation/trial/a').exists())
            masks = read(run.path / 'segmentation/trial/semantic_masks.json')
            self.assertEqual(masks['status'], 'REJECTED')
            self.assertIsNone(masks['panoramas'][0]['artifacts'])

    def test_unavailable_model_is_unknown(self):
        with Run(self.config, 'unavailable').locked() as run:
            self.prepared(run)
        # This environment is not the qualified GPU one: the runner must report UNKNOWN.
        args = ['--run', str(run.path), '--config', str(self.config)]
        self.assertEqual(gpu.main(args + ['--trial', 'a']), 2)
        raw = read(run.path / 'segmentation/raw/a/masks.json')
        self.assertEqual(raw['status'], 'UNKNOWN')
        self.assertFalse(raw['masks'])
        self.assertFalse(raw['provenance']['environment']['qualified'])
        # --all is refused after an UNKNOWN trial.
        self.assertEqual(gpu.main(args + ['--all']), 1)
        self.assertFalse((run.path / 'segmentation/raw/b').exists())
        with Run(self.config, 'unavailable').locked() as run:
            with self.assertRaisesRegex(RuntimeError, 'UNKNOWN'):
                run.stage('seg_trial', stages.seg_trial, requires=('seg_faces',))
            gate = read(run.path / 'segmentation/trial/trial_gate.json')
            self.assertEqual(gate['decision'], 'UNKNOWN')
            self.assertEqual(run.state['stages']['seg_trial']['status'], 'failed')
            masks = read(run.path / 'segmentation/trial/semantic_masks.json')
            self.assertEqual(masks['status'], 'UNKNOWN')
            self.assertFalse(masks['accepted_masks'])
            self.assertFalse((run.path / 'segmentation/trial/a').exists())

    def test_gpu_lock_pins_and_mac_is_not_evidence(self):
        expected = pins()
        self.assertEqual(expected['torch'], '2.14.1')
        self.assertEqual(expected['triton'], '3.8.0')
        self.assertEqual(expected['cuda'], '13.0')
        self.assertRegex(expected['sam3_commit'], '^[0-9a-f]{40}$')
        self.assertRegex(expected['python'], r'^3\.12\.\d+$')
        if not qualify()['found'].get('cuda_available'):
            self.assertFalse(qualify()['qualified'])

    def plain_config(self, name, scene=None, glass=False):
        """A two-panorama scene without mirror (and without glass unless asked)."""
        folder = self.root / name
        (folder / 'input').mkdir(parents=True)
        for pano in ('a', 'b'):
            erp = np.full((WIDTH // 2, WIDTH, 3), 128, np.uint8)
            if glass:
                erp[erp_pixels(GLASS)] = (0, 0, 255)
            erp[-1, -1] = ord(pano)
            Image.fromarray(erp).save(folder / f'input/{pano}.png')
        config = {**read(self.config), 'input': 'input', 'output': 'runs'}
        if scene is not None:
            config['scene'] = scene
        write(folder / 'config.json', config)
        return folder / 'config.json'

    def run_trial_and_all(self, config):
        with Run(config, 'r').locked() as run:
            faces = self.prepared(run)
            self.segment(run, faces, faces['trial_panorama'])
            try:
                run.stage('seg_trial', stages.seg_trial, requires=('seg_faces',))
            except RuntimeError:
                pass
            gate = read(run.path / 'segmentation/trial/trial_gate.json')
            if gate['decision'] != 'PASS':
                return gate, None
            for pano in faces['panoramas']:
                self.segment(run, faces, pano)
            run.stage('auto_mask', stages.auto_mask, requires=('seg_trial',))
            return gate, read(run.path / 'semantic_masks.json')

    def test_undeclared_scene_without_glass_stays_unknown(self):
        gate, masks = self.run_trial_and_all(self.plain_config('undeclared'))
        self.assertEqual(gate['decision'], 'UNKNOWN')
        self.assertEqual(gate['expected_classes'], ['glass', 'mirror'])
        self.assertFalse(gate['expected_classes_declared'])
        self.assertIn('glass_detected', {g['name'] for g in gate['gates'] if g['result'] == 'UNKNOWN'})
        self.assertIsNone(masks)

    def test_declared_scene_without_glass_or_mirror_is_accepted(self):
        gate, masks = self.run_trial_and_all(self.plain_config(
            'declared', {'expected_classes': ['floor', 'wall'], 'trial_panorama': 'b'}))
        self.assertEqual(gate['panorama_id'], 'b')
        self.assertEqual(gate['decision'], 'PASS', gate['gates'])
        names = {g['name']: g for g in gate['gates']}
        self.assertNotIn('glass_detected', names)
        self.assertEqual(names['glass_not_expected']['result'], 'PASS')
        self.assertEqual(names['floor_detected']['result'], 'PASS')
        self.assertEqual(names['wall_detected']['result'], 'PASS')
        self.assertEqual(masks['status'], 'ACCEPTED')
        self.assertEqual(masks['expected_classes'], ['floor', 'wall'])
        self.assertEqual(masks['multiview_panoramas'], {'glass': [], 'mirror': []})

    def test_undeclared_glass_detection_passes_and_stays_masked(self):
        gate, masks = self.run_trial_and_all(self.plain_config(
            'surprise', {'expected_classes': ['floor']}, glass=True))
        self.assertEqual(gate['decision'], 'PASS', gate['gates'])
        names = {g['name']: g for g in gate['gates']}
        self.assertIn('masked conservatively', names['glass_not_expected']['evidence']['note'])
        self.assertEqual(masks['status'], 'ACCEPTED')
        self.assertGreater(masks['panoramas'][0]['fractions']['glass'], 0)   # still excluded from geometry

    def test_declared_class_never_detected_stays_unknown(self):
        gate, masks = self.run_trial_and_all(self.plain_config(
            'silent', {'expected_classes': ['floor', 'furniture']}))
        self.assertEqual(gate['decision'], 'UNKNOWN')
        names = {g['name']: g['result'] for g in gate['gates']}
        self.assertEqual(names['floor_detected'], 'PASS')
        self.assertEqual(names['furniture_detected'], 'UNKNOWN')
        self.assertIsNone(masks)

    def test_scene_declaration_is_validated(self):
        for scene, message in (({'expected_classes': ['lamp']}, 'expected_classes'),
                               ({'other': 1}, 'scene accepts'),
                               ({'trial_panorama': 'z'}, 'not an input panorama')):
            config = self.plain_config(f'bad-{len(message)}-{message[:5]}', scene)
            with self.assertRaisesRegex(ValueError, message):
                with Run(config, 'r').locked() as run:
                    self.prepared(run)

    def test_neighbor_check_is_lenient_only_for_undeclared_groups(self):
        presence = lambda glass: {'glass': glass, 'mirror': False,
                                  'glass_candidate': glass, 'mirror_candidate': False}
        results = {'a': {'status': 'OK', 'presence': presence(True)},
                   'b': {'status': 'OK', 'presence': presence(False)}}
        declared = fusion.neighbor_checks(results, ['a', 'b'], {'expected_classes': ['glass', 'mirror']})
        undeclared = fusion.neighbor_checks(results, ['a', 'b'], {'expected_classes': []})
        self.assertEqual(declared['a'][0]['result'], 'FAIL')
        self.assertEqual(undeclared['a'][0]['result'], 'PASS')

    def test_diagnostic_partition_is_never_hard_coded(self):
        class Plain:
            config = {}
            path = self.root
            sources = [Path('x/R1.jpg')]

            def require(self, name):
                pass
        write(self.root / 'gate_results.json', {'permissions': {'research_training': 'UNKNOWN'}})
        stages.partition(Plain())
        self.assertEqual(read(self.root / 'split.json')['status'], 'not_proposed')

    def test_masked_experiment_does_not_reuse_provisional_partition(self):
        class Masked:
            config = {'semantic_run': 'seg'}
            path = self.root
            sources = []

            def require(self, name):
                pass
        write(self.root / 'quality.json', {})
        write(self.root / 'gate_results.json', {'permissions': {'research_training': 'PASS'}})
        stages.partition(Masked())
        split = read(self.root / 'split.json')
        self.assertEqual(split['status'], 'not_proposed')
        self.assertIsNone(split['train'])

    def test_adapter_refuses_full_erp(self):
        with self.assertRaisesRegex(ValueError, 'ERP'):
            SAM3Segmenter.segment(None, Image.new('RGB', (8, 4)), PROMPTS)

    def test_pairwise_iou_and_seam_dilation(self):
        n = np.array([2, 2, 3])
        self.assertEqual(fusion.pairwise_iou(n, np.array([2, 0, 3])), 1.)
        self.assertEqual(fusion.pairwise_iou(n, np.array([1, 1, 0])), 0.)
        mask = np.zeros((8, 16), bool)
        mask[4, 0] = True
        self.assertTrue(fusion.wrap_dilate(mask, 1)[4, -1])

    @staticmethod
    def cap(width, lon_deg, lat_deg, radius_deg):
        d = fusion.erp_directions(width)
        lon, lat = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
        center = np.array([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)])
        return d @ center > np.cos(np.deg2rad(radius_deg))

    def test_seam_continuous_mask_crossing_seam_passes(self):
        # Pointwise mask spanning the seam: identical on both sides up to discretization.
        mask = self.cap(2048, 180, 30, 25)
        self.assertTrue(mask[:, 0].any() and mask[:, -1].any())
        result = fusion.seam_continuity(mask)
        self.assertTrue(result['passed'], result)

    def test_seam_r0010009_equivalent_boundary_near_seam_passes(self):
        # A region whose lateral edge lies ~1 degree from the seam reproduces the
        # R0010009 observation (0.0458 > 0.02 with the former raw metric).
        mask = self.cap(2048, 161, 10, 20)
        result = fusion.seam_continuity(mask)
        self.assertGreater(result['seam_mismatch'], POLICY['max_seam_mismatch'])
        self.assertAlmostEqual(result['seam_mismatch'], .0458, delta=.01)
        self.assertGreaterEqual(result['reference_max'], result['seam_mismatch'])
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['threshold'], POLICY['max_seam_mismatch'])

    def test_seam_cut_mask_fails(self):
        mask = np.zeros((1024, 2048), bool)
        mask[300:700, :200] = True     # stops dead at column 0, nothing at column W-1
        result = fusion.seam_continuity(mask)
        self.assertEqual(result['seam_mismatch'], 1.)
        self.assertFalse(result['passed'])

    def test_components_and_holes_wrap_across_seam(self):
        ring = np.zeros((64, 128), bool)
        ring[20:40, :10] = ring[20:40, -10:] = True
        ring[25:35, :5] = ring[25:35, -5:] = False        # hole straddling the seam
        holes = fusion.enclosed_holes(ring)
        self.assertTrue(holes[30, 0] and holes[30, -1])
        candidates = np.zeros((64, 128), bool)
        candidates[10:20, :6] = candidates[10:20, -6:] = True
        seeds = np.zeros_like(candidates)
        seeds[15, 2] = True
        self.assertTrue(fusion.connected_to(candidates, seeds)[15, -2])

    def test_fusion_is_roll_invariant_and_detects_non_circular_processing(self):
        width = 512
        observers = np.full((width // 2, width), 4, np.uint8)
        votes = {g: np.zeros_like(observers) for g in fusion.GROUPS}
        glass = self.cap(width, 180, 0, 20)
        votes['glass'][glass] = 3
        votes['reflection'][self.cap(width, 180, 0, 26) & ~glass] = 1
        votes['glass'][self.cap(width, 180, 0, 6)] = 0      # pane interior: an enclosed hole
        decision = fusion.decide(observers, votes)
        masks = fusion.output_masks(decision, width)
        self.assertTrue(decision['holes'].any())
        self.assertEqual(fusion.seam_check(observers, votes, decision, masks)['result'], 'PASS')

        def flat_holes(mask):     # former non-circular behaviour: seam columns as outside
            import cv2
            _, labels = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=4)
            outside = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
            return ~mask & ~np.isin(labels, outside)
        original = fusion.enclosed_holes
        fusion.enclosed_holes = flat_holes
        try:
            decision = fusion.decide(observers, votes)
            masks = fusion.output_masks(decision, width)
            result = fusion.seam_check(observers, votes, decision, masks)
        finally:
            fusion.enclosed_holes = original
        self.assertEqual(result['result'], 'FAIL')
        self.assertFalse(result['evidence']['roll_invariant'])

    def test_seam_failure_rejects_semantic_masks(self):
        with Run(self.config, 'seam').locked() as run:
            faces = self.prepared(run)
            self.segment(run, faces, 'a')
            run.stage('seg_trial', stages.seg_trial, requires=('seg_faces',))
            self.segment(run, faces, 'b')
            original = fusion.seam_continuity
            fusion.seam_continuity = lambda mask: {**original(mask), 'passed': False}
            try:
                run.stage('auto_mask', stages.auto_mask, requires=('seg_trial',))
            finally:
                fusion.seam_continuity = original
            masks = read(run.path / 'semantic_masks.json')
            self.assertEqual(masks['status'], 'REJECTED')
            self.assertFalse(masks['accepted_masks'])
            seam = {c['name']: c for c in read(run.path / 'mask_consistency.json')
                    ['panoramas']['a']['checks']}['seam_discontinuity']
            self.assertEqual(seam['result'], 'FAIL')
            observed = seam['evidence']['masks']['reflective_candidate']
            self.assertIn('seam_mismatch', observed)
            self.assertEqual(observed['threshold'], POLICY['max_seam_mismatch'])

    def test_erp_directions_invert_projection(self):
        from theta_pipeline.geometry import erp_coordinates
        d = fusion.erp_directions(64)
        u, v = erp_coordinates(d, 64, 32)
        np.testing.assert_allclose(u, np.broadcast_to(np.arange(64), u.shape), atol=1e-4)
        np.testing.assert_allclose(v, np.broadcast_to(np.arange(32)[:, None], v.shape), atol=1e-4)


if __name__ == '__main__':
    unittest.main()
