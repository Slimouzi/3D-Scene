"""VEI-01: are errors larger near the stitching seam of the Theta Z1's two lenses? (CPU, read-only)

    python -m theta_pipeline.stitch_seam --prep Output/runs/<prep-run> \
        [--inspection Output/runs/<prep-run>/inspection/<config>-<checkpoint>-v2] [--seam-yaw 0]

Hypothesis, to be checked on the overlays before reading the tables: the camera stitched
its two fisheyes along the great circle orthogonal to the lens axis, which is the
panorama's forward axis (+z, ERP centre) rotated by --seam-yaw about the vertical. With
the default, the seam is the two meridians at ±90° longitude: it passes through the
zenith and the nadir and crosses the horizon at the centre of horizon faces 5 and 7.
If in-camera zenith correction tilted the panorama, the real seam is tilted with it; the
overlays show where the assumed seam lies so a mismatch can be seen.

For each direction, the seam distance is asin(|d · lens_axis|), in degrees (0 on the seam,
90 on a lens axis). Since the seam passes through both poles, distance is confounded with
latitude (zenith, nadir, tripod): every table is also given for the horizon band, where
|latitude| < 35°.

- SfM: every observation of the train and validation cameras given to gsplat (the test
  set is not opened), with its reprojection error and camera depth. The error is the angle
  between the observed and the projected rays, in arcminutes: in pixels, the same angle
  counts up to twice as much at a face edge as at its centre, and the assumed seam lies at
  face centres while other candidate yaws lie at face edges (1 px ≈ 6.7′ at the centre of
  a 1024-px, 90° face). Depth is split at
  the median over all observations: stitching errors are a parallax effect, larger on
  near objects.
- Rendering (optional): the validation faces of an existing v2 inspection (full model),
  from their saved reference, render and weights panels. Within a panorama the faces
  overlap; each direction is counted once, in the face that owns it (largest cosine with
  the face axis). Train faces of the inspection were chosen by content and are not used.

Nothing is thresholded, masked or changed: counts, medians, p90, mean absolute error and
PSNR are reported per seam-distance bin, in a new attempt folder.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .gsplat_preflight import load_verified, verify_prep
from .segmentation.provenance import git_commit
from .storage import digest, now, read, write

BINS = (0., 5., 15., 45., 90.)
HORIZON_DEG = 35.
SETS = ('train', 'validation')
HORIZON_FACES = (4, 5, 6, 7)          # pitch 0, yaw 0/90/180/270 in stages.rotations()
SWEEP_YAWS = tuple(range(0, 180, 5))  # a seam plane is unchanged by a 180° yaw


def lens_axis(seam_yaw_deg=0.):
    """Unit lens axis in the panorama frame (x right, y down, z forward)."""
    yaw = np.radians(seam_yaw_deg)
    return np.array([np.sin(yaw), 0., np.cos(yaw)])


def seam_distance(directions, axis):
    """Angular distance (degrees) of unit directions to the plane orthogonal to `axis`."""
    return np.degrees(np.arcsin(np.clip(np.abs(np.asarray(directions) @ axis), 0, 1)))


def latitude(directions):
    """Latitude in degrees, positive up (y is down)."""
    return np.degrees(np.arcsin(np.clip(-np.asarray(directions)[..., 1], -1, 1)))


def pixel_directions(K, rotation, xy):
    """Panorama-frame unit rays of pixel coordinates (centres at +0.5, as COLMAP and gsplat)."""
    K, xy = np.asarray(K, float), np.asarray(xy, float).reshape(-1, 2)
    rays = np.stack(((xy[:, 0] - K[0, 2]) / K[0, 0], (xy[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(xy))), -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays @ np.asarray(rotation, float)


def face_directions(size, rotation, K=None):
    """Panorama-frame unit ray of every pixel centre of a face."""
    K = K if K is not None else [[size / 2, 0, size / 2], [0, size / 2, size / 2], [0, 0, 1]]
    y, x = np.mgrid[:size, :size]
    return pixel_directions(K, rotation, np.stack((x + .5, y + .5), -1).reshape(-1, 2)).reshape(size, size, 3)


def owned(directions, rotation, panorama_rotations):
    """True where this face's axis is the closest among the panorama's faces (ties: first face)."""
    axes = np.asarray([np.asarray(r)[2] for r in panorama_rotations])
    best = np.argmax(directions @ axes.T, axis=-1)
    index = next(i for i, r in enumerate(panorama_rotations) if np.allclose(r, rotation))
    return best == index


def bin_index(distance):
    return np.clip(np.digitize(distance, BINS[1:-1]), 0, len(BINS) - 2)


def bin_labels():
    return [f'{int(a)}–{int(b)}°' if b < 90 else f'> {int(a)}°' for a, b in zip(BINS[:-1], BINS[1:])]


def residual_rows(errors, distance):
    """Per seam-distance bin: count, median and p90 of angular reprojection errors (arcminutes)."""
    rows, index = [], bin_index(distance)
    for k, label in enumerate(bin_labels()):
        values = errors[index == k]
        rows.append({'bin': label, 'count': int(len(values)),
                     'median_arcmin': float(np.median(values)) if len(values) else None,
                     'p90_arcmin': float(np.quantile(values, .9)) if len(values) else None})
    return rows


def render_rows(abs_error, sq_error, distance):
    """Per seam-distance bin: pixels, mean absolute error (0–1) and PSNR of the pooled MSE."""
    rows, index = [], bin_index(distance)
    for k, label in enumerate(bin_labels()):
        inside = index == k
        n = int(inside.sum())
        mse = float(sq_error[inside].mean()) if n else None
        rows.append({'bin': label, 'pixels': n, 'mean_abs_error': float(abs_error[inside].mean()) if n else None,
                     'psnr': None if mse is None else (float('inf') if mse == 0 else float(-10 * np.log10(mse)))})
    return rows


def yaw_sweep(directions, values, statistic, extra_yaw=0.):
    """Control for scene content: the 0–5° / > 45° contrast for every candidate seam yaw.

    Errors depend on what the scene shows in each direction, so a contrast at the assumed
    seam means little alone. It supports the hypothesis only if the assumed yaw stands out
    among all yaws: `rank` is the share of yaws whose contrast is at least as large.
    """
    rows = []
    for yaw in sorted(set(SWEEP_YAWS) | {extra_yaw % 180}):
        index = bin_index(seam_distance(directions, lens_axis(yaw)))
        near, far = values[index == 0], values[index == len(BINS) - 2]
        ratio = None
        if len(near) and len(far) and statistic(far) > 0:
            ratio = float(statistic(near) / statistic(far))
        rows.append({'yaw_deg': yaw, 'near_count': int(len(near)), 'ratio': ratio})
    return rows


def sweep_rank(rows, yaw):
    ratios = [r['ratio'] for r in rows if r['ratio'] is not None]
    own = next((r['ratio'] for r in rows if r['yaw_deg'] == yaw % 180), None)
    if own is None or not ratios:
        return None
    return float(np.mean([x >= own for x in ratios]))


def bands(directions):
    """'all' and 'horizon' (|latitude| < HORIZON_DEG) selections."""
    return {'all': np.ones(len(directions), bool), 'horizon': np.abs(latitude(directions)) < HORIZON_DEG}


def verified_views(output, manifest):
    split_run = output / manifest['split_run']
    rel = 'sfm_import/views.json'
    if digest(split_run / rel) != read(split_run / 'run.json')['stages']['import_sfm']['artifacts'][rel]:
        raise RuntimeError(f'{split_run.name}/{rel} changed')
    return {v['sfm_name']: v for v in read(split_run / rel)['views']}


def panorama_rotations(views, pano):
    faces = sorted((int(name.split('/')[0].removeprefix('pano_camera')), v) for name, v in views.items()
                   if v['panorama_id'] == pano)
    return [np.asarray(v['T_face_from_panorama'])[:3, :3] for _, v in faces]


def sfm_observations(cameras, views, by_image, points):
    """Per observation: set, panorama, angular reprojection error (′), camera depth, observed direction."""
    from .gsplat_camera_check import project
    out = {'set': [], 'panorama': [], 'error': [], 'depth': [], 'direction': []}
    for group, entries in cameras.items():
        for camera in entries:
            observations = by_image.get(camera['name'], [])
            if not observations:
                continue
            xy = np.asarray([xy for _, xy in observations], float)
            uv, depth = project(camera['K'], camera['world_to_camera'], [points[p]['xyz'] for p, _ in observations])
            front = depth > 0
            rotation = np.asarray(views[camera['name']]['T_face_from_panorama'])[:3, :3]
            out['set'] += [group] * int(front.sum())
            out['panorama'] += [camera['panorama_id']] * int(front.sum())
            observed = pixel_directions(camera['K'], rotation, xy[front])
            projected = pixel_directions(camera['K'], rotation, uv[front])
            cosine = np.clip(np.sum(observed * projected, axis=1), -1, 1)
            out['error'].append(np.degrees(np.arccos(cosine)) * 60)
            out['depth'].append(depth[front])
            out['direction'].append(observed)
    return {'set': np.asarray(out['set']), 'panorama': np.asarray(out['panorama']),
            'error': np.concatenate(out['error']) if out['error'] else np.zeros(0),
            'depth': np.concatenate(out['depth']) if out['depth'] else np.zeros(0),
            'direction': np.concatenate(out['direction']) if out['direction'] else np.zeros((0, 3))}


def sfm_tables(obs, axis):
    distance = seam_distance(obs['direction'], axis)
    split = float(np.median(obs['depth'])) if len(obs['depth']) else None
    tables = {}
    for group in SETS:
        in_set = obs['set'] == group
        for band, selected in bands(obs['direction']).items():
            for depth_name, depth_ok in (('all', np.ones(len(in_set), bool)),
                                         ('near', obs['depth'] <= (split or 0)), ('far', obs['depth'] > (split or 0))):
                keep = in_set & selected & depth_ok
                tables[f'{group}/{band}/{depth_name}'] = residual_rows(obs['error'][keep], distance[keep])
    return tables, split


def sfm_sweeps(obs, seam_yaw=0.):
    """Median-residual contrast per candidate yaw, horizon band, per set."""
    horizon = bands(obs['direction'])['horizon']
    return {group: yaw_sweep(obs['direction'][(obs['set'] == group) & horizon],
                             obs['error'][(obs['set'] == group) & horizon], np.median, seam_yaw)
            for group in SETS}


def render_tables(faces, axis, seam_yaw=0.):
    """faces: dicts with panorama_id, reference, render, weights (arrays), rotation, panorama_rotations, K."""
    pooled, sweep = {}, []
    for face in faces:
        size = face['reference'].shape[0]
        directions = face_directions(size, face['rotation'], face.get('K'))
        valid = (face['weights'] > 0) & owned(directions, face['rotation'], face['panorama_rotations'])
        difference = face['render'].astype(float) / 255 - face['reference'].astype(float) / 255
        abs_error, sq_error = np.abs(difference).mean(-1), (difference ** 2).mean(-1)
        d = directions[valid]
        for key in ('all', face['panorama_id']):
            entry = pooled.setdefault(key, {'abs': [], 'sq': [], 'dir': []})
            entry['abs'].append(abs_error[valid])
            entry['sq'].append(sq_error[valid])
            entry['dir'].append(d)
    tables = {}
    for key, entry in pooled.items():
        directions = np.concatenate(entry['dir'])
        abs_error, sq_error = np.concatenate(entry['abs']), np.concatenate(entry['sq'])
        distance = seam_distance(directions, axis)
        for band, selected in bands(directions).items():
            tables[f'{key}/{band}'] = render_rows(abs_error[selected], sq_error[selected], distance[selected])
            if key == 'all' and band == 'horizon':
                sweep = yaw_sweep(directions[selected], abs_error[selected], np.mean, seam_yaw)
    return tables, sweep


def seam_overlay(images, rotations, axis, K, width=0.35):
    """Horizon faces side by side, assumed seam in magenta, 5° band edges in cyan."""
    strips = []
    for image, rotation in zip(images, rotations):
        canvas = np.asarray(image.convert('RGB')).copy()
        distance = seam_distance(face_directions(canvas.shape[0], rotation, K), axis)
        canvas[np.abs(distance - 5) < width] = (0, 220, 255)
        canvas[distance < width] = (255, 0, 255)
        strips.append(canvas)
    return Image.fromarray(np.concatenate(strips, axis=1))


def new_attempt(root):
    root.mkdir(parents=True, exist_ok=True)
    n = 1 + max((int(p.name.removeprefix('attempt-')) for p in root.glob('attempt-*') if p.name[8:].isdigit()),
                default=0)
    target = root / f'attempt-{n:03d}'
    target.mkdir()
    return target


def load_inspection_faces(output, inspection, views, validation_names):
    record = read(inspection / 'inspection.json')
    if record.get('test_loaded'):
        raise RuntimeError(f'{inspection.name}: inspection reports test_loaded')
    faces = []
    for face in read(inspection / 'validation-full' / 'inspection.json')['faces']:
        if face['camera'] not in validation_names:
            raise RuntimeError(f"{face['camera']}: not a validation camera of this preparation")
        if not face.get('files'):
            raise RuntimeError(f"{face['camera']}: inspection has no saved panels")
        arrays = {k: np.asarray(Image.open(inspection / 'validation-full' / face['files'][k]))
                  for k in ('reference', 'render', 'weights')}
        view = views[face['camera']]
        faces.append({'camera': face['camera'], 'panorama_id': face['panorama_id'], **arrays,
                      'rotation': np.asarray(view['T_face_from_panorama'])[:3, :3], 'K': view['K'],
                      'panorama_rotations': panorama_rotations(views, face['panorama_id'])})
    return faces, record


def run(prep, inspection=None, seam_yaw=0.):
    from .gsplat_prep import load_model, verified_source
    prep = Path(prep).resolve()
    output = prep.parent
    problems = verify_prep(prep)
    if problems:
        raise RuntimeError('; '.join(problems))
    manifest = read(prep / 'gsplat_inputs/gsplat_inputs.json')
    split_run = output / manifest['split_run']
    verified_source(split_run, ('import_sfm',))
    views = verified_views(output, manifest)
    component = read(split_run / 'sfm_import/sfm_import.json')['component']
    model = load_model(split_run / f'sfm_import/sfm/sparse/{component}')
    by_image = {}
    for pid, point in model['points'].items():
        for name, xy in point['track']:
            by_image.setdefault(name, []).append((pid, xy))
    cameras = {group: read(prep / f'gsplat_inputs/cameras_{group}.json')['cameras'] for group in SETS}
    axis = lens_axis(seam_yaw)
    obs = sfm_observations(cameras, views, by_image, model['points'])
    sfm, depth_split = sfm_tables(obs, axis)
    sweeps = sfm_sweeps(obs, seam_yaw)
    target = new_attempt(prep / 'inspection' / 'stitch_seam')
    report = {'schema_version': 1, 'prep_run': prep.name, 'test_loaded': False, 'git_commit': git_commit(),
              'hypothesis': {'seam_yaw_deg': seam_yaw, 'lens_axis_panorama_frame': axis.tolist(),
                             'statement': 'seam = great circle orthogonal to the lens axis; to be checked on '
                                          'overlays/ before reading the tables', 'checked': False},
              'bins_deg': list(BINS), 'horizon_band_deg': HORIZON_DEG,
              'sfm': {'observations': int(len(obs['error'])), 'depth_split_median': depth_split, 'tables': sfm,
                      'yaw_sweep': sweeps, 'rank_of_hypothesis': {g: sweep_rank(r, seam_yaw) for g, r in sweeps.items()}},
              'render': None, 'quality_thresholds': 'none', 'created_at': now()}
    if inspection:
        inspection = Path(inspection).resolve()
        faces, record = load_inspection_faces(output, inspection, views,
                                              {c['name'] for c in cameras['validation']})
        tables, sweep = render_tables(faces, axis, seam_yaw)
        report['render'] = {'inspection': str(inspection.relative_to(prep)), 'training': record.get('training'),
                            'checkpoint': record.get('checkpoint'), 'faces': [f['camera'] for f in faces],
                            'tables': tables, 'yaw_sweep': sweep, 'rank_of_hypothesis': sweep_rank(sweep, seam_yaw)}
    overlays = target / 'overlays'
    overlays.mkdir()
    records = {c['name']: c for group in SETS for c in cameras[group]}
    for pano in sorted({c['panorama_id'] for c in records.values()}):
        names = [f'pano_camera{i}/{pano}.png' for i in HORIZON_FACES]
        if not all(n in records for n in names):
            continue
        images = [Image.open(load_verified(output, records[n]['image'])) for n in names]
        seam_overlay(images, [np.asarray(views[n]['T_face_from_panorama'])[:3, :3] for n in names], axis,
                     records[names[0]]['K']).save(overlays / f'{pano}.jpg', quality=88)
    write(target / 'stitch_seam.json', report)
    (target / 'stitch_seam.md').write_text(markdown(report))
    return target


def sweep_lines(report):
    yaw = report['hypothesis']['seam_yaw_deg']
    entries = [(f'SfM {g}, médiane des résidus', rows, report['sfm']['rank_of_hypothesis'][g])
               for g, rows in report['sfm']['yaw_sweep'].items()]
    if report['render']:
        entries.append(('Rendu validation, erreur absolue moyenne', report['render']['yaw_sweep'],
                        report['render']['rank_of_hypothesis']))
    lines = ['| Mesure | Contraste au lacet supposé | Min | Médiane | Max | Rang du lacet supposé |',
             '|---|---:|---:|---:|---:|---:|']
    for label, rows, rank in entries:
        ratios = [r['ratio'] for r in rows if r['ratio'] is not None]
        own = next((r['ratio'] for r in rows if r['yaw_deg'] == yaw % 180), None)
        if not ratios:
            lines.append(f'| {label} | — | — | — | — | — |')
            continue
        lines.append(f'| {label} | {fmt(own, 2)} | {fmt(min(ratios), 2)} | {fmt(float(np.median(ratios)), 2)} | '
                     f'{fmt(max(ratios), 2)} | {fmt(rank, 2)} |')
    return lines


def fmt(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def excess(rows, key):
    """Value in the 0–5° bin over the value beyond 45°, when both exist."""
    near, far = rows[0][key], rows[-1][key]
    return None if near is None or far in (None, 0) else near / far


def markdown(report):
    h = report['hypothesis']
    lines = [f"# VEI-01 — erreurs et raccord des objectifs — {report['prep_run']}", '',
             f"Hypothèse : raccord = grand cercle orthogonal à l’axe des objectifs, lacet {h['seam_yaw_deg']}° "
             '(méridiens ±90° pour 0°). **Vérifier sur `overlays/` avant de lire les tableaux** : le raccord '
             'supposé (magenta) doit passer sur les défauts de raccord visibles (objets proches dédoublés ou '
             'coupés). Bande de 5° en cyan.', '',
             'Le raccord passe par le zénith et le nadir : la distance au raccord est liée à la latitude. '
             f"Lire en priorité la bande d’horizon (|latitude| < {report['horizon_band_deg']:.0f}°). "
             'Aucun seuil ; test non chargé.', '',
             '## Contrôle par balayage du lacet', '',
             'Contraste = statistique à 0–5° du raccord / statistique au-delà de 45°, bande d’horizon, pour '
             'chaque lacet candidat (0 à 175°, pas de 5°). Le contenu de la scène crée des contrastes partout : '
             'le raccord supposé n’est soutenu que s’il se distingue. Rang = part des lacets dont le contraste '
             'est au moins aussi grand (petit = se distingue).', '',
             *sweep_lines(report), '',
             f"## Résidus de reprojection SfM ({report['sfm']['observations']} observations)", '',
             'Écart angulaire entre rayon observé et rayon projeté, en minutes d’arc (1 px ≈ 6,7′ au centre '
             'd’une face de 1024 px à 90°) : en pixels, les bords de face pèseraient jusqu’à deux fois plus.', '',
             f"Proches / lointains : profondeur caméra ≤ / > médiane ({fmt(report['sfm']['depth_split_median'])}, "
             'unités de reconstruction).', '']
    for key, rows in report['sfm']['tables'].items():
        ratio = excess(rows, 'median_arcmin')
        lines += [f"### {key}  (médiane 0–5° / > 45° : {fmt(ratio, 2)})", '',
                  '| Distance au raccord | Observations | Médiane (′) | p90 (′) |', '|---|---:|---:|---:|']
        lines += [f"| {r['bin']} | {r['count']} | {fmt(r['median_arcmin'], 2)} | {fmt(r['p90_arcmin'], 2)} |"
                  for r in rows]
        lines.append('')
    if report['render']:
        r = report['render']
        lines += [f"## Erreur de rendu, faces de validation ({r['training']} / {r['checkpoint']})", '',
                  'Chaque direction comptée une fois (face propriétaire), pixels de poids nul exclus.', '']
        for key, rows in r['tables'].items():
            lines += [f'### {key}', '', '| Distance au raccord | Pixels | Erreur absolue moyenne | PSNR (dB) |',
                      '|---|---:|---:|---:|']
            lines += [f"| {x['bin']} | {x['pixels']} | {fmt(x['mean_abs_error'], 4)} | {fmt(x['psnr'], 2)} |"
                      for x in rows]
            lines.append('')
    else:
        lines += ['Rendu : aucune inspection fournie (`--inspection`).', '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description='VEI-01: errors versus distance to the lens stitching seam')
    parser.add_argument('--prep', required=True)
    parser.add_argument('--inspection', help='v2 inspection folder of a training of this preparation')
    parser.add_argument('--seam-yaw', type=float, default=0., help='lens-axis yaw in degrees (default 0)')
    args = parser.parse_args(argv)
    try:
        target = run(args.prep, args.inspection, args.seam_yaw)
    except Exception as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1
    print(target / 'stitch_seam.md')
    return 0


if __name__ == '__main__':
    sys.exit(main())
