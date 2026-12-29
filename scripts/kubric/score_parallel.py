import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def get_args():
    p = argparse.ArgumentParser(description="FVMD, Best-of-K, LRTL and mode coverage on the Kubric-A benchmark, one process per scene.")
    p.add_argument("sample_path", type=Path)
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["rval", "rood"], default="rval", help="rood: out-of-distribution")
    p.add_argument("--whn_time_resampling", action="store_true",
                   help="resample the simulated and the generated tracks to 24 points on [0, 2] s, as in the WHN paper")
    p.add_argument("--include_gt", action="store_true")
    p.add_argument("--jobs", type=int, default=16, help="scenes scored at the same time")
    p.add_argument("--threads", type=int, default=4, help="BLAS/OpenMP threads per scene")
    p.add_argument("--scene_idx", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--part", type=Path, default=None, help=argparse.SUPPRESS)
    return p.parse_args()


def score_scene(args):
    import torch
    import trackbench.__main__ as tb
    seqbundle = tb.get_seqbundles(args.data_root, prefix=tb.scene_prefix(args.split))[args.scene_idx]
    seed_metrics, metric_res, gt, pd = tb.evaluate_scene(
        seqbundle, args.sample_path, args.data_root, has_camera=False, include_gt=args.include_gt,
        whn_time_resampling=args.whn_time_resampling)
    tmp = str(args.part) + ".tmp"
    torch.save(dict(metric_res=metric_res, seed_metrics=seed_metrics, pd=pd, gt=gt), tmp)
    os.replace(tmp, args.part)


def main():
    args = get_args()
    if args.scene_idx is not None:
        return score_scene(args)
    t0 = time.time()
    import torch
    import trackbench.__main__ as tb
    n = len(tb.get_seqbundles(args.data_root, prefix=tb.scene_prefix(args.split)))
    if n == 0:
        raise FileNotFoundError(f"No {args.split} scenes found in {args.data_root}")
    with tempfile.TemporaryDirectory(prefix="score_parallel_") as tmpdir:
        parts = [Path(tmpdir) / f"scene_{i:02d}.pt" for i in range(n)]
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                   OPENBLAS_NUM_THREADS=str(args.threads), PYTHONWARNINGS="ignore")
        base = [sys.executable, os.path.abspath(__file__), str(args.sample_path), "--data_root", str(args.data_root),
                "--output", str(args.output), "--split", args.split]
        base += ["--whn_time_resampling"] if args.whn_time_resampling else []
        base += ["--include_gt"] if args.include_gt else []
        pending, running, failed = list(range(n)), {}, []
        while pending or running:
            while pending and len(running) < args.jobs:
                i = pending.pop(0)
                running[i] = subprocess.Popen(base + ["--scene_idx", str(i), "--part", str(parts[i])], env=env,
                                              stdout=subprocess.DEVNULL)
            for i, proc in list(running.items()):
                if proc.poll() is not None:
                    del running[i]
                    if proc.returncode != 0 or not parts[i].is_file():
                        failed.append(i)
            time.sleep(1)
        if failed:
            raise RuntimeError(f"scenes {failed} failed")
        loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in parts]
    all_seq_metrics = [d["metric_res"] for d in loaded]
    all_seed_metrics = [m for d in loaded for m in d["seed_metrics"]]
    results = {
        "path": str(args.sample_path),
        "queryversion": tb.QUERY_VERSION,
        "dataset": args.split,
        "time_resampling": "whn_both" if args.whn_time_resampling else "frames",
    }
    means, excluded = tb.aggregate(all_seq_metrics, all_seed_metrics)
    results.update(means)
    dataset_results, failed = tb.compute_metrics_for_dataset([d["pd"] for d in loaded], [d["gt"] for d in loaded],
                                                             include_gt=args.include_gt)
    results.update(dataset_results)
    excluded.update(failed)
    tb.write_results(args.output, all_seq_metrics, all_seed_metrics, results, excluded)
    print(f"{n} scenes, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
