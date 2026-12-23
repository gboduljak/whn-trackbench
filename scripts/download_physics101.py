import argparse
import io
import json
import shutil
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trackbench.physics101 import (GRID_HEIGHT, GRID_WIDTH, NUM_EXAMPLES, NUM_FRAMES, REPO_ID,  # noqa: E402
                                   REVISION, SCENARIOS, SPLIT, VIEWS)

NUM_TRACKS = GRID_HEIGHT * GRID_WIDTH
WANTED = {
    "trajectories__trajectories": (NUM_TRACKS, NUM_FRAMES, 2),
    "trajectories__visibility": (NUM_TRACKS, NUM_FRAMES),
}
SKIPPED = {"frames", "features"}


def _save(path, array):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    tmp.replace(path)


def _write_view(out, clip, view, arrays):
    folder = out / f"{clip}_{view}"
    folder.mkdir(parents=True, exist_ok=True)
    _save(folder / "tracks.npy", arrays["trajectories__trajectories"].astype(np.float32, copy=False))
    visibility = arrays["trajectories__visibility"]
    assert np.isin(visibility, (0.0, 1.0)).all(), f"{clip}_{view}: visibility is not binary"
    _save(folder / "visibility.npy", visibility > 0.5)


def extract_tar(tar_path, out):
    rows = []
    clip, texts, arrays = None, {}, {}

    def flush():
        if clip is None:
            return
        missing = [(v, m) for v in VIEWS for m in WANTED if m not in arrays.get(v, {})]
        if missing or set(texts) != {"object", "scenario"}:
            raise ValueError(f"{tar_path.name}: clip {clip} is incomplete ({missing}, {sorted(texts)})")
        if texts["scenario"] not in SCENARIOS:
            raise ValueError(f"{tar_path.name}: clip {clip} has the unknown scenario {texts['scenario']!r}")
        for view in VIEWS:
            _write_view(out, clip, view, arrays[view])
            rows.append({"name": f"{clip}_{view}", "clip": clip, "view": view,
                         "scenario": texts["scenario"], "object": texts["object"], "tar": tar_path.name})

    with tarfile.open(tar_path, mode="r|") as tar:
        for member in tar:
            if not member.isfile():
                continue
            key, _, rest = member.name.partition(".")
            if "/" in key or ".." in member.name:
                raise ValueError(f"Unexpected file in archive: {member.name}")
            if key != clip:
                flush()
                clip, texts, arrays = key, {}, {}
            if rest in ("object.txt", "scenario.txt"):
                texts[rest[:-4]] = tar.extractfile(member).read().decode().strip()
                continue
            view, _, name = rest.partition("_")
            name = name.removesuffix(".npy")
            if view not in VIEWS or name not in WANTED and name not in SKIPPED:
                raise ValueError(f"Unexpected file in archive: {member.name}")
            if name in SKIPPED:
                continue
            array = np.load(io.BytesIO(tar.extractfile(member).read()), allow_pickle=False)
            if array.shape != WANTED[name]:
                raise ValueError(f"{member.name}: shape {array.shape}, expected {WANTED[name]}")
            arrays.setdefault(view, {})[name] = array
        flush()
    return rows


def main():
    parser = argparse.ArgumentParser(description="Download the Physics 101 validation split in the layout trackbench reads.")
    parser.add_argument("--out", type=Path, default=Path("data/physics101"), help="local directory to extract to")
    parser.add_argument("--tars_dir", type=Path, default=None,
                        help="folder with validation/*.tar that is already downloaded (skips the download)")
    parser.add_argument("--keep_archives", action="store_true", help="keep the downloaded tars in <out>/.archives")
    parser.add_argument("--max_workers", type=int, default=6)
    args = parser.parse_args()

    dest = args.out / SPLIT
    archives = args.tars_dir
    if archives is None:
        from huggingface_hub import snapshot_download
        archives = args.out / ".archives"
        snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, local_dir=archives,
                          allow_patterns=[f"{SPLIT}/*.tar"], max_workers=args.max_workers)
    tars = sorted((archives / SPLIT).glob("*.tar"))
    if not tars:
        raise FileNotFoundError(f"no tars in {archives / SPLIT}")

    print(f"extracting {len(tars)} tars to {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(args.max_workers, len(tars))) as pool:
        futures = [pool.submit(extract_tar, tar, dest) for tar in tars]
        rows = [row for future in futures for row in future.result()]
    rows.sort(key=lambda row: row["name"])
    names = [row["name"] for row in rows]
    if len(rows) != NUM_EXAMPLES or len(set(names)) != NUM_EXAMPLES:
        raise RuntimeError(f"expected {NUM_EXAMPLES} examples, extracted {len(rows)} ({len(set(names))} distinct)")
    with open(dest / "manifest.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    if args.tars_dir is None and not args.keep_archives:
        shutil.rmtree(archives)
    print(f"{len(rows)} examples; --data_root {args.out}")


if __name__ == "__main__":
    main()
