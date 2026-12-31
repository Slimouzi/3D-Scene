"""Export a trained checkpoint as a standard 3DGS PLY with a browser viewer (read-only).

    python -m theta_pipeline.gsplat_export --prep Output/runs/<prep-run> \
        --config configs/gsplat-<name>.json [--checkpoint step_003000.pt]
    cd Output/runs/<prep-run>/export/<name>-<checkpoint> && python3 -m http.server 8000

Writes `<prep>/export/<training>-<checkpoint>/`: `scene.ply`, `scene.json` and
`index.html` (Three.js + Spark, viewer/index.html). The checkpoint is read, never written;
its SHA-256 is checked before and after. Default checkpoint: the one selected on validation.

PLY layout (the INRIA 3DGS convention read by Spark and most viewers): x y z, nx ny nz
(zeros), f_dc_0..2, f_rest_* channel-major (all coefficients of R, then G, then B),
opacity (logit), scale_0..2 (log), rot_0..3 (w x y z, normalized). Only the spherical
harmonics of the degree active at that step are written, as gsplat renders them.

Coordinates stay in the reconstruction frame (COLMAP world, arbitrary scale, y not
aligned with gravity). `scene.json` gives the viewer the train camera stations
(camera-to-world, OpenCV axes) and an up direction: the mean of the horizon faces'
-y axes (panorama down, camera zenith-corrected). Test cameras are never opened.
"""
import argparse
import shutil
import sys
from pathlib import Path
import numpy as np
from .storage import digest, now, read, write

VIEWER = Path(__file__).resolve().parents[1] / 'viewer' / 'index.html'
HORIZON_FACE = 'pano_camera4/'          # pitch 0, yaw 0 in stages.rotations()


def ply_bytes(means, log_scales, quats, opacity_logits, sh0, shN, degree):
    """Binary little-endian 3DGS PLY of float32 arrays (gsplat parameter conventions)."""
    means = np.asarray(means, np.float32)
    n = len(means)
    rest = (degree + 1) ** 2 - 1
    shN = np.asarray(shN, np.float32).reshape(n, -1, 3)
    if shN.shape[1] < rest:
        raise ValueError(f'{shN.shape[1]} higher-order coefficients for degree {degree}')
    f_rest = shN[:, :rest, :].transpose(0, 2, 1).reshape(n, 3 * rest)
    quats = np.asarray(quats, np.float32)
    quats = quats / np.linalg.norm(quats, axis=1, keepdims=True).clip(1e-12)
    columns = ([('x', means[:, 0]), ('y', means[:, 1]), ('z', means[:, 2])]
               + [(f'n{a}', np.zeros(n, np.float32)) for a in 'xyz']
               + [(f'f_dc_{k}', np.asarray(sh0, np.float32).reshape(n, 3)[:, k]) for k in range(3)]
               + [(f'f_rest_{k}', f_rest[:, k]) for k in range(3 * rest)]
               + [('opacity', np.asarray(opacity_logits, np.float32).reshape(n))]
               + [(f'scale_{k}', np.asarray(log_scales, np.float32)[:, k]) for k in range(3)]
               + [(f'rot_{k}', quats[:, k]) for k in range(4)])
    if not all(np.isfinite(values).all() for _, values in columns):
        raise ValueError('non-finite Gaussian parameter: export refused')
    data = np.empty(n, dtype=[(name, '<f4') for name, _ in columns])
    for name, values in columns:
        data[name] = values
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {n}',
              *[f'property float {name}' for name, _ in columns], 'end_header']
    return ('\n'.join(header) + '\n').encode('ascii') + data.tobytes()


def read_ply(blob):
    """Structured array of a PLY written by ply_bytes (tests and checks)."""
    end = blob.index(b'end_header\n') + len(b'end_header\n')
    names = [line.split()[-1] for line in blob[:end].decode('ascii').splitlines()
             if line.startswith('property')]
    return np.frombuffer(blob[end:], dtype=[(name, '<f4') for name in names])


def camera_to_world(world_to_camera):
    T = np.asarray(world_to_camera, float)
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def stations(cameras):
    """One station per panorama (its horizon face), ordered by name, and the up direction."""
    horizon = sorted((c for c in cameras if c['name'].startswith(HORIZON_FACE)), key=lambda c: c['name'])
    if not horizon:
        raise RuntimeError('no horizon face (pano_camera4) among the train cameras')
    poses = [camera_to_world(c['world_to_camera']) for c in horizon]
    up = -np.mean([p[:3, 1] for p in poses], axis=0)
    up /= np.linalg.norm(up)
    return [{'panorama_id': c['panorama_id'], 'camera_to_world': p.tolist()}
            for c, p in zip(horizon, poses)], up.tolist()


def export(prep, cfg, checkpoint=None):
    import torch
    prep = Path(prep).resolve()
    training = prep / 'training' / cfg['name']
    status = read(training / 'training.json')
    if status['status'] != 'completed':
        raise RuntimeError(f"training {cfg['name']} is {status['status']}")
    chosen = checkpoint or read(training / 'selection.json')['checkpoint']
    source = training / 'checkpoints' / chosen
    if not source.is_file():
        raise RuntimeError(f'{chosen} is not a checkpoint of {cfg["name"]}')
    sha = digest(source)
    saved = torch.load(source, map_location='cpu', weights_only=False)
    p = {k: v.detach().cpu().numpy() for k, v in saved['params'].items()}
    degree = int(saved['sh_degree'])
    blob = ply_bytes(p['means'], p['scales'], p['quats'], p['opacities'], p['sh0'], p['shN'], degree)
    if digest(source) != sha:
        raise RuntimeError('the checkpoint changed during export')
    target = prep / 'export' / f"{cfg['name']}-{source.stem}"
    if target.exists():
        raise RuntimeError(f'{target} exists: exports are never overwritten')
    target.mkdir(parents=True)
    (target / 'scene.ply').write_bytes(blob)
    cameras = read(prep / 'gsplat_inputs/cameras_train.json')['cameras']
    points, up = stations(cameras)
    write(target / 'scene.json', {
        'schema_version': 1, 'prep_run': prep.name, 'training': cfg['name'], 'checkpoint': chosen,
        'checkpoint_sha256': sha, 'step': saved['step'], 'sh_degree': degree, 'gaussians': int(len(p['means'])),
        'ply': 'scene.ply', 'ply_sha256': digest(target / 'scene.ply'),
        'frame': 'reconstruction (COLMAP world), arbitrary scale; camera axes x right, y down, z forward',
        'up': up, 'stations': points, 'test_loaded': False,
        'status': 'witness: not a validated product delivery; navigation not validated',
        'created_at': now()})
    shutil.copyfile(VIEWER, target / 'index.html')
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description='Export a gsplat checkpoint as PLY with a browser viewer')
    parser.add_argument('--prep', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', help='file in the training checkpoints (default: selected one)')
    args = parser.parse_args(argv)
    try:
        target = export(args.prep, read(args.config), args.checkpoint)
    except Exception as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == '__main__':
    sys.exit(main())
