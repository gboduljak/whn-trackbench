import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.interpolate import make_splprep
from scipy.spatial.transform import Rotation

NUM_FRAMES = 24
FPS = 12
TRACK_FILE = "gridtracks32x32.pt"


def get_grid32(mask):
    def pixel_center_grid(h, w):
        y, x = np.meshgrid(
            np.arange(h, dtype=np.float32) + 0.5,
            np.arange(w, dtype=np.float32) + 0.5,
            indexing='ij'
        )
        grid = np.stack([y, x], axis=-1)
        return grid
    grid = pixel_center_grid(256, 256)[::8, ::8, :].reshape(-1, 2)
    gridy = grid[..., 0]
    gridx = grid[..., 1]
    ids = mask[gridy.astype(np.int32), gridx.astype(np.int32)].flatten()
    ids = ids.astype(np.float32)
    return np.concatenate([gridy[:, None], gridx[:, None], ids[:, None]], axis=-1)


def get_query_points_for_sequence(dataseq_path: Path, seq_name: str) -> np.ndarray:
    mask = np.array(Image.open(sorted((dataseq_path / seq_name).glob("*_mask.png"))[0]))
    return get_grid32(mask)


def interpolate_trajectory(tracks, times, n_points=100):
    interpolated_tracks = []
    for p in range(tracks.shape[1]):
        x = tracks[:, p, :2].float().numpy()
        u = times.float().numpy()
        t = np.linspace(0, 2.0, n_points)
        sp, _ = make_splprep(x.T, u=u)
        xy = np.array(sp(t)).T
        interpolated_tracks.append(xy)
    interpolated_tracks = np.stack(interpolated_tracks, axis=1)
    interpolated_tracks = torch.from_numpy(interpolated_tracks).float()
    return interpolated_tracks


def interpolate_visibility(vis, times, n_points=100):
    t = np.linspace(0, 2.0, n_points)
    u = times.float().numpy()
    return torch.from_numpy(np.stack([np.interp(t, u, v) > 0.5 for v in vis.float().numpy().T], axis=1))


def sticky_time_clipping(tracks, vis=None, min=-256, max=512, axis=1):
    t = tracks.clone()
    if vis is None:
        v = torch.ones_like(t[..., :1], dtype=torch.bool, device=t.device)
    else:
        v = vis.clone().bool().view(*t.shape[:-1], 1)
    valid = (t > min).float().cumprod(axis=axis).bool()
    v = v & valid.any(dim=-1, keepdim=True)
    t = torch.where(valid, t, min)
    valid = (t < max).float().cumprod(axis=axis).bool()
    v = v & valid.any(dim=-1, keepdim=True)
    t = torch.where(valid, t, max)
    if vis is None:
        return t
    return t, v.view(*vis.shape)


def load_camera_params(data_path: Path, seq: str):
    with (data_path / seq / "metadata.json").open("r") as f:
        metadata = json.load(f)
    h, w = metadata['flags']['resolution'], metadata['flags']['resolution']

    focal = torch.tensor(metadata['camera']['focal_length'])
    sensor = torch.tensor(metadata['camera']['sensor_width'])
    f_x = focal / sensor * w
    f_y = focal / sensor * h
    p_x = 0.5 * w
    p_y = 0.5 * h
    intrinsics = torch.tensor([[f_x, 0, -p_x],
                               [0, -f_y, -p_y],
                               [0, 0, -1.0]])
    ts = torch.tensor(metadata['camera']['positions'])
    quats = np.array(metadata['camera']['quaternions'])
    Rs = torch.from_numpy(np.stack(
        [Rotation.from_quat(q, scalar_first=True).as_matrix() for q in quats]))
    Rts = torch.eye(4).repeat(len(Rs), 1, 1)
    Rts[:, :3, :3] = Rs
    Rts[:, :3, 3] = ts
    return intrinsics, Rts


def load_estimated_trajectories(path: Path):
    tracks = torch.load(path, map_location="cpu", weights_only=True).float()
    if tracks.ndim != 4 or tracks.shape[1] != NUM_FRAMES or tracks.shape[3] != 2:
        raise ValueError(f"{path}: shape {tuple(tracks.shape)}, expected [K, {NUM_FRAMES}, N, 2]")
    if not torch.isfinite(tracks).all():
        raise ValueError(f"{path}: predictions are not finite")
    return tracks, torch.arange(NUM_FRAMES, dtype=torch.float32) / FPS


def find_seed(sample_path: Path, seq: str):
    seeds = sorted((sample_path / seq).rglob(TRACK_FILE)) if (sample_path / seq).is_dir() else []
    if len(seeds) != 1:
        raise FileNotFoundError(f"{sample_path / seq}: {len(seeds)} files {TRACK_FILE}, expected one")
    return seeds[0]


def get_seqbundles(data_path: Path, prefix: str):
    seqs = defaultdict(list)
    for seq in data_path.iterdir():
        if not seq.is_dir() or not seq.name.startswith(prefix):
            continue
        scene, _, rollout = seq.name.rpartition("-")
        if not scene or not rollout.isdigit():
            raise ValueError(f"{seq}: cannot parse scene and rollout from the name")
        seqs[scene].append((int(rollout), seq))
    return [
        [path for _, path in sorted(seqs[scene], key=lambda x: x[0])]
        for scene in sorted(seqs.keys())
    ]


def _to_json_compat_key(v):
    if isinstance(v, str):
        return v
    elif isinstance(v, (int, float)):
        return v
    elif isinstance(v, bool):
        return v
    elif isinstance(v, Path):
        return str(v)
    else:
        raise ValueError(f"Unsupported key type: {type(v)}")


def _to_json_compat_value(v):
    if isinstance(v, (int, float, bool, str)):
        return v
    elif isinstance(v, Path):
        return str(v)
    elif isinstance(v, (torch.Tensor, np.ndarray)):
        return v.tolist()
    else:
        raise ValueError(f"Unsupported value type: {type(v)}")


def to_json_compatible(d):
    if isinstance(d, dict):
        return {_to_json_compat_key(k): to_json_compatible(v) for k, v in d.items()}
    elif isinstance(d, (list, tuple)):
        return [to_json_compatible(i) for i in d]
    else:
        return _to_json_compat_value(d)
