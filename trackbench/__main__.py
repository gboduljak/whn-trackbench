import argparse
import json
import logging
import math
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import tabulate
import torch
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from .metrics import difference_between_trajectory_bundles, low_rankness
from .metrics.coverage import coverage
from .metrics.original_fvmd import fvmd as original_fvmd
from .metrics.rigid_fit import rigid_fit
from .utils import (FPS, NUM_FRAMES, find_seed, get_query_points_for_sequence, get_seqbundles, interpolate_trajectory,
                    interpolate_visibility, load_camera_params, load_estimated_trajectories, sticky_time_clipping,
                    to_json_compatible)

LOGGER = logging.getLogger(__name__)

SPLITS = ("rval", "rood")
QUERY_VERSION = "grid32"
GRID_SHAPE = (32, 32)

WHN_METRICS = {
    "FVMD (D)": "FVMD_original_dataset",
    "FVMD (S)": "FVMD_original_scene",
    "Best-of-K": "best_of_k",
    "LRTL (ALL)": "low_rankness",
    "LRTL (FG)": "low_rankness_nonbg",
}
ADDITIONAL_METRICS = {
    "3D rigid fit (px)": "rigid_fit_nonbg",
    "3D rigid fit, with background (px)": "rigid_fit",
    "3D rigid fit, share of positions left out": "rigid_fit_excluded",
    "Object motion (px)": "object_motion",
}


def compute_metrics_for_seed(tracks, ids, K, Rt, pt3d, prefix=""):
    metrics = {}
    prefix = prefix.rstrip("_") + "_" if prefix else ""
    metrics[f"{prefix}low_rankness"] = low_rankness(tracks, ids).item()
    metrics[f"{prefix}low_rankness_nonbg"] = low_rankness(
        tracks, ids, bgnd=False).item()
    if pt3d is not None:
        world_to_pixels = K.double() @ torch.linalg.inv(Rt.double())[:3]
        fit = rigid_fit(tracks.numpy(), ids.numpy(), pt3d.numpy(), world_to_pixels.numpy())
        metrics.update({f"{prefix}{k}": v for k, v in fit.items()})
    return metrics


def aggregate_seed_metrics(seed_metrics):
    metrics = {}
    for k, v in seed_metrics[0].items():
        if isinstance(v, (float, int, np.ndarray, torch.Tensor)):
            metrics[k] = np.nanmean([m[k] for m in seed_metrics])
    return metrics


def compute_metrics_for_scene(pd_trajectories, gt_trajectories, gt_vis, self_check=False, additional_metrics_only=False):
    metric_res = {}
    pd_clipped = sticky_time_clipping(pd_trajectories, axis=1)
    metric_res.update(coverage(pd_clipped, gt_trajectories))
    if self_check:
        for suffix, generated in (("check", gt_trajectories[1::2]), ("cross_check", pd_clipped[1::2])):
            metric_res.update({f"{k}_{suffix}": v for k, v in coverage(generated, gt_trajectories[0::2]).items()})
    if additional_metrics_only:
        return metric_res
    differences = difference_between_trajectory_bundles(
        gt_trajectories, pd_trajectories, gt_vis)
    metric_res["best_of_k"] = differences.min()

    if self_check:
        differences = difference_between_trajectory_bundles(
            gt_trajectories[0::2], gt_trajectories[1::2], gt_vis[0::2])
        metric_res["best_of_k_check"] = differences.min()
        differences = difference_between_trajectory_bundles(
            gt_trajectories[0::2], pd_trajectories[1::2], gt_vis[0::2])
        metric_res["best_of_k_cross_check"] = differences.min()

    def tryornan(func, *args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (ValueError, RuntimeError):
            return np.nan

    b, f, n, c = pd_trajectories.shape
    pdt = pd_trajectories.reshape(b, f, *GRID_SHAPE, c).numpy()
    gtt = gt_trajectories.reshape(b, f, *GRID_SHAPE, c).numpy()
    metric_res["FVMD_original_scene"] = tryornan(original_fvmd, pdt, gtt)
    if self_check:
        metric_res["FVMD_original_scene_check"] = tryornan(
            original_fvmd, gtt[0::2], gtt[1::2])
        metric_res["FVMD_original_scene_cross_check"] = tryornan(
            original_fvmd, pdt[0::2], gtt[1::2])
    return metric_res


def compute_metrics_for_dataset(all_pd_tracks, all_gt_tracks, include_gt=False):
    pdt = torch.cat(all_pd_tracks, dim=0)
    b, f, n, c = pdt.shape
    pdt = pdt.view(b, f, *GRID_SHAPE, c).numpy()
    gtt = torch.cat(all_gt_tracks, dim=0)
    b, f, n, c = gtt.shape
    gtt = gtt.view(b, f, *GRID_SHAPE, c).numpy()
    inputs = {"FVMD_original_dataset": (pdt, gtt)}
    if include_gt:
        inputs.update(FVMD_original_dataset_check=(gtt[0::2], gtt[1::2]),
                      FVMD_original_dataset_cross_check=(pdt[0::2], gtt[1::2]))
    results, failed = {}, {}
    for key, (generated, reference) in inputs.items():
        try:
            results[key] = original_fvmd(generated, reference)
        except (ValueError, RuntimeError) as e:
            LOGGER.error(f"{key} failed: {e}")
            results[key], failed[key] = np.nan, 1
    return results, failed


def aggregate(all_seq_metrics, all_seed_metrics):
    def numeric(metrics):
        return {k for k, v in metrics.items()
                if not k.startswith("_") and (isinstance(v, (float, int)) or torch.is_tensor(v) or isinstance(v, np.ndarray))}

    seq_keys = numeric(all_seq_metrics[0])
    sample_keys = numeric(all_seed_metrics[0])
    results, excluded = {}, {}
    for k in sorted(seq_keys):
        results[k] = np.nanmean([m[k] for m in all_seq_metrics]).item()
        results[f"{k}_std"] = np.nanstd([m[k] for m in all_seq_metrics]).item()
    for k in sorted(seq_keys):
        values = [m[k] for m in (all_seed_metrics if k in sample_keys else all_seq_metrics)]
        n = int((~np.isfinite(np.array([float(v) for v in values]))).sum())
        if n:
            excluded[k] = n
    return results, excluded


def load_reference(dataset_path, seq, r, c):
    ref_trajectories_path = (
        dataset_path /
        seq /
        f'{seq.split("_", 3)[3]}_00_tracks.npz'
    )
    ref_data = np.load(ref_trajectories_path)
    ref_traj = torch.from_numpy(ref_data["tracks"]).float()
    ref_vis = torch.from_numpy(ref_data["vis"]).bool()
    ref_traj = ref_traj[:, r, c]
    ref_vis = ~ref_vis[:, r, c]

    ref_traj, ref_vis = sticky_time_clipping(
        ref_traj,
        ref_vis,
        axis=0,
        min=-256,
        max=512
    )
    return ref_traj, ref_vis, ref_data


def load_sequence(dataset_path, seq, r, c):
    cache = dataset_path / seq / f"cache_{QUERY_VERSION}_reference.pt"
    queries = torch.stack([r, c], dim=1)
    if cache.exists():
        try:
            data = torch.load(cache, weights_only=True, map_location="cpu")
        except (OSError, EOFError, RuntimeError):
            data = None
        if data is not None and torch.equal(data["queries"], queries):
            return data["tracks"], data["vis"], data["pt3d"]
    tracks, vis, ref_data = load_reference(dataset_path, seq, r, c)
    pt3d = torch.from_numpy(ref_data["world_pos"][0, r, c]).float() if "world_pos" in ref_data else None
    try:
        temporary = cache.with_name(f"{cache.name}.{os.getpid()}.temp")
        torch.save(dict(queries=queries, tracks=tracks, vis=vis, pt3d=pt3d), temporary)
        os.replace(temporary, cache)
    except OSError:
        pass
    return tracks, vis, pt3d


def scene_prefix(split):
    return f"movi_a_{split}_"


def _one_thread():
    torch.set_num_threads(1)
    _one_thread.limits = threadpool_limits(limits=1)


def evaluate_scene(seqbundle, sample_path, dataset_path, has_camera, include_gt=False, whn_time_resampling=False,
                   additional_metrics_only=False):
    gt_trajectories = []
    gt_vis = []
    pd_trajectories = []
    seed_metrics = []
    for seqpath in tqdm(seqbundle, desc="Sequences", leave=False):
        seq = seqpath.name
        q = torch.from_numpy(get_query_points_for_sequence(dataset_path, seq)).long()
        r, c, ids = q[:, 0], q[:, 1], q[:, 2]
        reference_tracks, reference_vis, pt3d = load_sequence(dataset_path, seq, r, c)
        if whn_time_resampling:
            reference_times = torch.arange(NUM_FRAMES, dtype=torch.float32) / FPS
            reference_tracks = interpolate_trajectory(reference_tracks, reference_times, n_points=24)
            reference_vis = interpolate_visibility(reference_vis, reference_times, n_points=24)
        gt_trajectories.append(reference_tracks)
        gt_vis.append(reference_vis)

        K = None
        Rt = None
        if has_camera:
            K, Rts = load_camera_params(dataset_path, seq)
            Rt = Rts[0]
        else:
            pt3d = None

        base_seed_metric = {}
        if include_gt or whn_time_resampling:
            base_seed_metric = compute_metrics_for_seed(reference_tracks, ids, K, Rt, pt3d, prefix="gt")

        seed = find_seed(sample_path, seq)
        all_tracks, times = load_estimated_trajectories(seed)
        if all_tracks.shape[2] != q.shape[0]:
            raise ValueError(f"{seed}: {all_tracks.shape[2]} tracks, expected {q.shape[0]}")
        for tracks in all_tracks:
            if whn_time_resampling:
                tracks = interpolate_trajectory(tracks, times, n_points=24)
            pd_trajectories.append(tracks)
            seed_metric = base_seed_metric.copy()
            seed_metric["path"] = str(seed.relative_to(sample_path))
            seed_metric.update(compute_metrics_for_seed(tracks, ids, K, Rt, pt3d))
            seed_metrics.append(seed_metric)

    metric_res = {
        "seq": seq,
    }
    metric_res.update(aggregate_seed_metrics(seed_metrics))
    gt_trajectories = torch.stack(gt_trajectories, dim=0)
    gt_vis = torch.stack(gt_vis, dim=0)
    pd_trajectories = torch.stack(pd_trajectories, dim=0)
    metric_res.update(compute_metrics_for_scene(
        pd_trajectories, gt_trajectories, gt_vis, self_check=include_gt, additional_metrics_only=additional_metrics_only))
    return seed_metrics, metric_res, gt_trajectories, pd_trajectories


def write_results(output, all_seq_metrics, all_seed_metrics, results, excluded):
    excluded = dict(sorted(excluded.items()), total=sum(excluded.values()))
    if excluded["total"]:
        LOGGER.warning(f"Non-finite values left out of the means: {excluded}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.temp")
    with temporary.open("w") as f:
        json.dump({"seq_metrics": to_json_compatible(all_seq_metrics), "seed_metrics": to_json_compatible(all_seed_metrics),
                   "results": results, "excluded": excluded}, f, indent=4, sort_keys=True)
    os.replace(temporary, output)
    print_results(results)
    print(f"Results saved to {output}")


def evaluate(sample_path, data_root, output, include_gt=False, additional_metrics_only=False, workers=1, split="rval"):
    seqbundles = get_seqbundles(data_root, prefix=scene_prefix(split))
    if len(seqbundles) == 0:
        raise FileNotFoundError(f"No {split} scenes found in {data_root}")
    has_camera = (seqbundles[0][0] / "metadata.json").exists()
    scene = partial(evaluate_scene, sample_path=sample_path, dataset_path=data_root, has_camera=has_camera,
                    include_gt=include_gt, additional_metrics_only=additional_metrics_only)
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_one_thread) as pool:
            scenes = list(tqdm(pool.map(scene, seqbundles), total=len(seqbundles), desc="Scenes", leave=False))
    else:
        scenes = [scene(seqbundle) for seqbundle in tqdm(seqbundles, desc="Scenes", leave=False)]
    all_seed_metrics = [metric for seed_metrics, *_ in scenes for metric in seed_metrics]
    all_seq_metrics, all_gt_tracks, all_pd_tracks = map(list, zip(*(s[1:] for s in scenes)))

    results = {
        "path": str(sample_path),
        "queryversion": QUERY_VERSION,
        "dataset": split,
        "time_resampling": "frames",
    }
    means, excluded = aggregate(all_seq_metrics, all_seed_metrics)
    results.update(means)
    if not additional_metrics_only:
        dataset_results, failed = compute_metrics_for_dataset(all_pd_tracks, all_gt_tracks, include_gt=include_gt)
        results.update(dataset_results)
        excluded.update(failed)
    write_results(output, all_seq_metrics, all_seed_metrics, results, excluded)
    return results


def print_results(results):
    def fmt(v):
        return v if isinstance(v, str) else f"{v:.6g}"

    print(f"\n{results['path']}  [{results['dataset']}, {results['queryversion']}, {results['time_resampling']}]")
    for title, names in (("WHN metric", WHN_METRICS), ("additional metric", ADDITIONAL_METRICS)):
        rows = [(name, fmt(results[key]), key) for name, key in names.items() if key in results]
        print(tabulate.tabulate(rows, headers=[title, "value", "key"], tablefmt="rounded_outline"))
    rows = [
        (k, fmt(v)) for k, v in results.items()
        if not isinstance(v, str) and not k.endswith("_std")
        and isinstance(v, (float, int)) and not math.isnan(v)
    ]
    print(tabulate.tabulate(rows, headers=["all metrics (mean over scenes)", "value"], tablefmt="simple"))


def main():
    parser = argparse.ArgumentParser(
        prog="python -m trackbench", description="Evaluate generated point trajectories on the Kubric-A benchmark.")
    parser.add_argument("sample_path", type=Path,
                        help="Directory with one sub-directory per benchmark sequence holding gridtracks32x32.pt.")
    parser.add_argument("--data_root", type=Path, required=True,
                        help="Folder with the benchmark sequences (<out>/256x256/train of scripts/download_benchmark.py).")
    parser.add_argument("--output", type=Path, required=True, help="Where to write the metrics JSON.")
    parser.add_argument("--split", choices=SPLITS, default="rval", help="rood: out-of-distribution (default: rval).")
    parser.add_argument("--include_gt", action="store_true",
                        help="Also compute metrics on the simulated tracks (gt_*) and *_check reference values.")
    parser.add_argument("--additional_metrics_only", action="store_true",
                        help="Only LRTL, the 3D rigid fit, object motion and mode coverage (no FVMD, no Best-of-K).")
    parser.add_argument("--workers", type=int, default=1,
                        help="Scenes evaluated at the same time, each in a process with one thread (default: 1).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
    evaluate(args.sample_path, args.data_root, args.output, include_gt=args.include_gt,
             additional_metrics_only=args.additional_metrics_only, workers=args.workers, split=args.split)


if __name__ == "__main__":
    main()
