import json
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import (EVAL_STRIDE, GRID_HEIGHT, GRID_OFFSET, GRID_STEP, GRID_WIDTH, IMAGE_HEIGHT, IMAGE_WIDTH, NUM_EVAL_POINTS,
               NUM_FRAMES, SPLIT, grid_index, grid_queries)

QUERY_TOLERANCE = 2.0

SEGMENTATION_DIR = Path(__file__).with_name("segmentation")
GEOMETRY_DIR = Path(__file__).with_name("geometry")

DEFORMABLE_CATEGORIES = ("dough", "h_rubber", "rubber")
OBJECT_CLASSES = ("rigid", "deformable", "liquid", "spring")
NON_RIGID = "non_rigid"


def read_manifest(data_root, split=SPLIT):
    path = Path(data_root) / split / "manifest.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/download_physics101.py")
    with open(path) as f:
        return [json.loads(line) for line in f]


def category_of(object_name):
    return object_name.rsplit("_", 1)[0]


def class_of(row):
    if row["scenario"] in ("liquid", "spring"):
        return row["scenario"]
    return "deformable" if category_of(row["object"]) in DEFORMABLE_CATEGORIES else "rigid"


def class_groups(cls):
    return (cls,) if cls == "rigid" else (cls, NON_RIGID)


def load_ground_truth(data_root, name, stride=EVAL_STRIDE, split=SPLIT):
    folder = Path(data_root) / split / name
    index = grid_index(stride)
    tracks = np.load(folder / "tracks.npy", mmap_mode="r")[index]
    visibility = np.load(folder / "visibility.npy", mmap_mode="r")[index]
    return np.ascontiguousarray(tracks.transpose(1, 0, 2)), np.ascontiguousarray(visibility.T)


class Predictions:

    def __init__(self, sample_dir, names=None):
        self.sample_dir = Path(sample_dir)
        if not self.sample_dir.is_dir():
            raise FileNotFoundError(f"{self.sample_dir} is not a directory")
        names = None if names is None else set(names)
        self._index = {}

        def add(name, path, key):
            if names is None or name in names:
                if name in self._index:
                    raise ValueError(f"{name} has two predictions: {self._index[name][0]} and {path}")
                self._index[name] = (path, key)

        for path in sorted(self.sample_dir.glob("*.npy")):
            add(path.stem, path, None)
        for path in sorted(self.sample_dir.glob("*.npz")):
            with zipfile.ZipFile(path) as archive:
                keys = [n[:-4] for n in archive.namelist() if n.endswith(".npy")]
            if keys == ["tracks"]:
                add(path.stem, path, "tracks")
            else:
                for key in keys:
                    add(key, path, key)
        if not self._index:
            raise FileNotFoundError(f"no predictions (.npy / .npz) in {self.sample_dir}")
        self._queries = grid_queries()

    def __contains__(self, name):
        return name in self._index

    def load(self, name, num_points):
        path, key = self._index[name]
        if key is None:
            tracks = np.load(path)
        else:
            with np.load(path) as archive:
                tracks = archive[key]
        tracks = np.asarray(tracks, dtype=np.float32)
        if tracks.ndim == 5:
            tracks = tracks.reshape(*tracks.shape[:2], -1, 2)
        if tracks.ndim == 3:
            tracks = tracks[None]
        if tracks.ndim != 4 or tracks.shape[1:] != (NUM_FRAMES, num_points, 2):
            raise ValueError(f"{path}{'' if key is None else ':' + key}: shape {tracks.shape}, expected "
                             f"(K, {NUM_FRAMES}, {num_points}, 2)")
        where = f"{path}{'' if key is None else ':' + key}"
        if not np.isfinite(tracks).all():
            raise ValueError(f"{where}: predictions are not finite")
        if num_points == len(self._queries):
            off = float(np.abs(tracks[:, 0] - self._queries).max())
            if off > QUERY_TOLERANCE:
                raise ValueError(
                    f"{where}: frame 0 is up to {off:.1f} px away from the query grid; it must hold the query points, "
                    f"as (x, y) pixels of the 256x464 frame in row-major order (y outer, x inner)")
        return tracks


@lru_cache(maxsize=None)
def load_segmentation(split=SPLIT):
    with open(SEGMENTATION_DIR / f"{split}_segments.json") as f:
        meta = json.load(f)
    with np.load(SEGMENTATION_DIR / f"{split}_labels.npz") as archive:
        names, labels = [str(n) for n in archive["names"]], archive["labels"]
    assert labels.shape == (len(names), IMAGE_HEIGHT, IMAGE_WIDTH)
    examples = {row["name"]: row for row in meta["examples"]}
    return {name: dict(examples[name], labels=labels[i], **{"class": class_of(examples[name])})
            for i, name in enumerate(names)}


def point_labels(label_map, stride=EVAL_STRIDE, margin=0):
    rows = (GRID_OFFSET - 0.5 + GRID_STEP * np.arange(GRID_HEIGHT)[::stride]).astype(int)
    cols = (GRID_OFFSET - 0.5 + GRID_STEP * np.arange(GRID_WIDTH)[::stride]).astype(int)
    if margin == 0:
        return label_map[np.ix_(rows, cols)].reshape(-1)
    structure = ndimage.iterate_structure(ndimage.generate_binary_structure(2, 2), margin)
    out = np.zeros(label_map.shape, np.uint8)
    out[ndimage.binary_dilation(label_map > 0, structure=structure)] = 255
    for i in np.unique(label_map[label_map > 0]):
        out[ndimage.binary_erosion(label_map == i, structure=structure)] = i
    return out[np.ix_(rows, cols)].reshape(-1)


@lru_cache(maxsize=None)
def load_geometry(split=SPLIT):
    with np.load(GEOMETRY_DIR / f"{split}_depth.npz") as archive:
        names, depth, intrinsics = [str(n) for n in archive["names"]], archive["depth"], archive["intrinsics"]
    assert depth.shape == (len(names), NUM_EVAL_POINTS) and intrinsics.shape == (len(names), 3, 3)
    pixels = np.concatenate([grid_queries(), np.ones((NUM_EVAL_POINTS, 1))], axis=1).astype(np.float64)
    out = {}
    for name, z, k in zip(names, depth.astype(np.float64), intrinsics.astype(np.float64)):
        points = pixels @ np.linalg.inv(k).T * np.where(z > 0, z, np.nan)[:, None]
        out[name] = (points, np.concatenate([k, np.zeros((3, 1))], axis=1))
    return out
