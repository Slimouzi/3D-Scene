"""Zero-click semantic segmentation on perspective faces, never on the full ERP.

This module is imported by both environments: keep it free of cv2, pycolmap and torch.
GPU inference lives in `sam3_segmenter` / `__main__`; CPU fusion lives in `fusion`.
"""
MODEL_ID = 'facebook/sam3'

PROMPTS = ('window', 'glass window', 'sliding glass door', 'large glass pane',
           'window frame', 'mirror', 'reflection', 'floor', 'wall', 'furniture',
           'person', 'tripod')

# Prompts are fused per group: a face votes for a group if any of its prompts fires.
GROUPS = {
    'glass': ('window', 'glass window', 'sliding glass door', 'large glass pane'),
    'mirror': ('mirror',),
    'reflection': ('reflection',),
    'window_frame': ('window frame',),
    'dynamic': ('person', 'tripod'),
    'floor': ('floor',),
    'wall': ('wall',),
    'furniture': ('furniture',),
}

# Versioned decision rules. Thresholds are NOT calibrated on annotated data yet:
# every decision derived from them is experimental (CTO/05, section 4).
POLICY = {
    'version': 'seg-policy-2',
    'calibrated': False,
    'confidence_threshold': 0.5,
    'face_border_px': 8,
    'min_area_fraction': 0.0005,
    'min_face_overlap_fraction': 0.2,
    'min_consistent_projections': 2,
    'consensus_fraction': 0.5,
    'fusion_max_width': 2048,
    'geometry_margin_deg': 1.0,
    'geometry_policy': (
        'Exclude from SfM: validated (>=2 agreeing faces, majority) glass, mirror, reflection '
        'and dynamic regions; enclosed holes of validated glass/mirror; unvalidated candidates '
        'connected to a validated region; pixels with no successful inference; all dilated by '
        'geometry_margin_deg. Isolated unvalidated candidates and single-projection pixels stay '
        'usable for SfM texture, are marked in unknown_mask and blocked for navigation.'),
    'appearance_weight_reflective': 128,
    'max_hole_fraction': 0.05,
    'max_seam_mismatch': 0.02,
    'seam_reference_columns': 16,
    'neighbors': 2,
    'trial': {'min_two_view_coverage': 0.99, 'max_failed_faces': 0,
              'min_pairwise_iou': 0.5, 'max_unknown_fraction': 0.35},
}

LABELS = {'other': 0, 'no_inference': 1, 'dynamic': 2, 'mirror': 3, 'glass': 4,
          'unknown_glass': 5, 'unknown_reflective': 6, 'window_frame': 7,
          'floor': 8, 'wall': 9, 'furniture': 10}


# Groups whose absence is evidence only if the scene declares them. A scene config lists
# the classes it expects ("scene": {"expected_classes": [...]}); without a declaration,
# glass and mirror are expected, so their absence stays UNKNOWN (fail closed).
DECLARED_GROUPS = ('glass', 'mirror')
SCENE_KEYS = {'expected_classes', 'trial_panorama'}


def scene_settings(config):
    """Validated scene declaration: expected classes and trial panorama (or None)."""
    scene = config.get('scene') or {}
    if not isinstance(scene, dict) or set(scene) - SCENE_KEYS:
        raise ValueError(f'scene accepts only {sorted(SCENE_KEYS)}')
    declared = 'expected_classes' in scene
    expected = scene.get('expected_classes', list(DECLARED_GROUPS))
    if not isinstance(expected, list) or set(expected) - set(GROUPS):
        raise ValueError(f'scene.expected_classes must be a list of {sorted(GROUPS)}')
    trial = scene.get('trial_panorama')
    if trial is not None and not isinstance(trial, str):
        raise ValueError('scene.trial_panorama must be a panorama id')
    return {'expected_classes': sorted(set(expected)), 'declared': declared, 'trial_panorama': trial}


def expects(settings, group):
    return group in settings['expected_classes']


def slug(prompt):
    return prompt.replace(' ', '_')
