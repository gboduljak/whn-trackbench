import argparse
import json
import logging
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tabulate
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from . import EVAL_STRIDE, NUM_EVAL_POINTS, NUM_EXAMPLES, NUM_FRAMES, SCENARIOS
from .data import (NON_RIGID, OBJECT_CLASSES, Predictions, class_groups, load_geometry, load_ground_truth,
                   load_segmentation, point_labels, read_manifest)
from ..metrics.rigid_fit import distance_summary, rigid_fit_residuals
from .metrics import (FUTURE_SLICE, PAPER_SLICE, frame_errors, frechet_distance, fvmd_features, low_rank_residual,
                      mse_summary, sample_counts, visible_squared_distance)

GROUPS = ("whn", "kubric", "additional_metrics")
LRTL_MARGIN = 1
LRTL_MIN_POINTS = 6
LRTL_MOVING = 4.0
NUM_COND = 1
CLASS_GROUPS = (*OBJECT_CLASSES, NON_RIGID)
EXAMPLE_GROUPS = ("all", *SCENARIOS, *(g for g in CLASS_GROUPS if g not in SCENARIOS))
RIGID_FIT_KEYS = ("rigid_fit", "rigid_fit_median", "rigid_fit_detached", "rigid_fit_attached", "object_motion")

_STATE = {}


def _init(data_root, sample_dir, groups, names):
    _STATE["threads"] = threadpool_limits(limits=1)
    _STATE.update(data_root=data_root, groups=groups, predictions=Predictions(sample_dir, names),
                  geometry=load_geometry() if "additional_metrics" in groups else None)


def point_instances(rows):
    segmentation = load_segmentation()
    out = {}
    for row in rows:
        seg = segmentation[row["name"]]
        out[row["name"]] = dict(
            inside=point_labels(seg["labels"], EVAL_STRIDE, margin=LRTL_MARGIN),
            objects=[s["id"] for s in seg["segments"] if s["cls"] == "object"], complete=seg["complete"],
            cls=seg["class"])
    return out


def _member(result, group):
    return group == "all" or group == result["scenario"] or group in class_groups(result["cls"])


def rigid_objects(seg, gt, visibility):
    travel = (np.linalg.norm(gt - gt[:1], axis=-1) * visibility).max(axis=0)
    for i in seg["objects"]:
        mask = seg["inside"] == i
        if mask.sum() >= LRTL_MIN_POINTS:
            yield i, mask, bool(np.median(travel[mask]) >= LRTL_MOVING)


def evaluate_example(task):
    row, seg = task
    name, groups = row["name"], _STATE["groups"]
    gt, visibility = load_ground_truth(_STATE["data_root"], name)
    pred = _STATE["predictions"].load(name, NUM_EVAL_POINTS)
    k = pred.shape[0]
    out = dict(name=name, scenario=row["scenario"], cls=seg["cls"], num_samples=k)

    if "whn" in groups:
        out["errors"] = frame_errors(pred, gt)
        cumulative = np.cumsum(pred.astype(np.float64), axis=0)
        out["mean_errors"] = {j: frame_errors(cumulative[j - 1] / j, gt) for j in sample_counts(k)}

    if "kubric" in groups:
        out["visible_sq_dist"] = visible_squared_distance(pred, gt, visibility)
        out["fvmd_pred"] = fvmd_features(pred)
        out["fvmd_gt"] = fvmd_features(gt[None])[0]
        if seg["cls"] == "rigid":
            instances = [dict(id=i, points=int(mask.sum()), moving=moving, pred=low_rank_residual(pred[:, :, mask]),
                              gt=float(low_rank_residual(gt[:, mask]))) for i, mask, moving in rigid_objects(seg, gt, visibility)]
            out["lrtl"] = dict(instances=instances, background=None)
            if seg["complete"]:
                background = seg["inside"] == 0
                out["lrtl"]["background"] = dict(
                    points=int(background.sum()), pred=low_rank_residual(pred[:, :, background]),
                    gt=float(low_rank_residual(gt[:, background])))

    if "additional_metrics" in groups and seg["cls"] == "rigid":
        points, projection = _STATE["geometry"][name]
        seen = visibility | (np.arange(len(gt)) < NUM_COND)[:, None]
        out["rigid_fit"] = []
        without_depth = without_positions = 0
        for i, mask, moving in rigid_objects(seg, gt, visibility):
            mask = mask & ~np.isnan(points[:, 2])
            if mask.sum() < LRTL_MIN_POINTS:
                without_depth += 1
                continue
            fit = [distance_summary(rigid_fit_residuals(points[mask], tracks[:, mask], projection, seen[:, mask],
                                                        min_points=LRTL_MIN_POINTS)) for tracks in (gt, *pred)]
            if None not in fit:
                motion = [np.sqrt((np.diff(tracks[:, mask], axis=0) ** 2).sum(-1).mean()) for tracks in (gt, *pred)]
                fit = np.column_stack([fit, motion])
                out["rigid_fit"].append(dict(id=i, points=int(mask.sum()), moving=moving, gt=fit[0], pred=fit[1:]))
            else:
                without_positions += 1
        out["rigid_fit_left_out"] = (without_depth, without_positions)
    return out


def _mean_dicts(dicts):
    first = dicts[0]
    if isinstance(first, dict):
        return {key: _mean_dicts([d[key] for d in dicts]) for key in first}
    return float(np.mean(dicts))


def _over_samples(values):
    values = np.asarray(values, dtype=np.float64)
    return {"sample_0": float(values[0]), "mean": float(values.mean()), "std": float(values.std()),
            "num_samples": int(len(values))}


def aggregate_whn(results):
    out = {}
    per_example = {r["name"]: {"frames_0_24": mse_summary(r["errors"], r["mean_errors"], PAPER_SLICE),
                               "frames_1_29": mse_summary(r["errors"], r["mean_errors"], FUTURE_SLICE)} for r in results}
    for scenario in SCENARIOS:
        rows = [per_example[r["name"]] for r in results if r["scenario"] == scenario]
        if rows:
            out[scenario] = dict(num_examples=len(rows), **_mean_dicts(rows))
    out["overall"] = dict(num_examples=len(results), **_mean_dicts(
        [{k: v for k, v in out[s].items() if k != "num_examples"} for s in SCENARIOS if s in out]))
    out["all"] = dict(num_examples=len(results), **_mean_dicts(list(per_example.values())))
    for group in EXAMPLE_GROUPS:
        rows = [per_example[r["name"]] for r in results if _member(r, group)]
        if rows and group not in out:
            out[group] = dict(num_examples=len(rows), **_mean_dicts(rows))
    return out


def _fvmd_over_samples(pred, gt):
    if len(gt) < 2:
        return None
    return _over_samples([frechet_distance(pred[:, j], gt) for j in range(pred.shape[1])])


def aggregate_kubric(results):
    out = {"fvmd": {}, "best_of_k_visible": {}, "lrtl": {}}
    k = results[0]["num_samples"]
    pred, gt = np.stack([r["fvmd_pred"] for r in results]), np.stack([r["fvmd_gt"] for r in results])
    for group in EXAMPLE_GROUPS:
        sel = np.array([_member(r, group) for r in results])
        if sel.any():
            out["fvmd"][group] = dict(num_examples=int(sel.sum()), **(_fvmd_over_samples(pred[sel], gt[sel]) or {}))
            dist = np.stack([r["visible_sq_dist"] for r, s in zip(results, sel) if s])
            out["best_of_k_visible"][group] = dict(
                num_examples=int(sel.sum()), **{str(j): float(dist[:, :j].min(axis=1).mean()) for j in sample_counts(k)})

    rigid = [r for r in results if r.get("lrtl", {}).get("instances")]
    for group in ("all", *SCENARIOS):
        rows = [r["lrtl"] for r in rigid if group in ("all", r["scenario"])]
        if not rows:
            continue
        objects = np.stack([np.mean([i["pred"] for i in row["instances"]], axis=0) for row in rows])
        instances = [i for row in rows for i in row["instances"]]
        entries = sum(2 * NUM_FRAMES * i["points"] for i in instances)
        res = dict(
            num_examples=len(rows), num_instances=len(instances),
            points_per_instance=float(np.mean([i["points"] for i in instances])),
            lrtl=_over_samples(objects.mean(axis=0)),
            lrtl_ground_truth=float(np.mean([np.mean([i["gt"] for i in row["instances"]]) for row in rows])),
            rms=_over_samples(np.sqrt(sum(np.square(i["pred"]) for i in instances) / entries)),
            rms_ground_truth=float(np.sqrt(sum(i["gt"] ** 2 for i in instances) / entries)),
        )
        moving = [[i for i in row["instances"] if i["moving"]] for row in rows]
        moving = [m for m in moving if m]
        if moving:
            res.update(
                num_moving_examples=len(moving), num_moving_instances=sum(len(m) for m in moving),
                lrtl_moving=_over_samples(np.stack([np.mean([i["pred"] for i in m], axis=0) for m in moving]).mean(axis=0)),
                lrtl_moving_ground_truth=float(np.mean([np.mean([i["gt"] for i in m]) for m in moving])))
        full = [row for row in rows if row["background"] is not None]
        if full:
            with_bg = np.stack([np.mean([i["pred"] for i in row["instances"]] + [row["background"]["pred"]], axis=0)
                                for row in full])
            res.update(
                num_complete_examples=len(full),
                lrtl_with_background=_over_samples(with_bg.mean(axis=0)),
                lrtl_with_background_ground_truth=float(np.mean(
                    [np.mean([i["gt"] for i in row["instances"]] + [row["background"]["gt"]]) for row in full])),
                background_rms=_over_samples(np.sqrt(
                    sum(np.square(row["background"]["pred"]) for row in full)
                    / sum(2 * NUM_FRAMES * row["background"]["points"] for row in full))),
            )
        out["lrtl"][group] = res
    return out


def aggregate_additional_metrics(results):
    out = {"rigid_fit": {}}
    for group in ("all", *SCENARIOS):
        rows = [r["rigid_fit"] for r in results if r.get("rigid_fit") and group in ("all", r["scenario"])]
        if not rows:
            continue
        res = dict(num_examples=len(rows), num_instances=sum(len(row) for row in rows))
        for suffix, chosen in (("", rows), ("_moving", [[i for i in row if i["moving"]] for row in rows])):
            chosen = [row for row in chosen if row]
            if not chosen:
                continue
            pred = np.nanmean(np.stack([np.nanmean([i["pred"] for i in row], axis=0) for row in chosen]), axis=0)
            observed = np.nanmean([np.nanmean([i["gt"] for i in row], axis=0) for row in chosen], axis=0)
            res[f"num_instances{suffix}"] = sum(len(row) for row in chosen)
            for j, key in enumerate(RIGID_FIT_KEYS):
                res[f"{key}{suffix}"] = _over_samples(pred[:, j])
                res[f"{key}{suffix}_ground_truth"] = float(observed[j])
        out["rigid_fit"][group] = res
    return out


def count_excluded(results):
    excluded = Counter()
    for r in results:
        without_depth, without_positions = r.get("rigid_fit_left_out", (0, 0))
        excluded["rigid_fit_objects_without_depth"] += without_depth
        excluded["rigid_fit_objects_without_valid_positions"] += without_positions
        for i in r.get("rigid_fit", []):
            for j, key in enumerate(RIGID_FIT_KEYS):
                excluded[key] += int(np.isnan(i["pred"][:, j]).sum())
                excluded[f"{key}_ground_truth"] += int(np.isnan(i["gt"][j]))
    excluded = {k: n for k, n in sorted(excluded.items()) if n}
    excluded["total"] = sum(excluded.values())
    if excluded["total"]:
        logging.getLogger(__name__).warning(f"left out of the means: {excluded}")
    return excluded


def print_report(results):
    k = results["num_samples"]
    print(f"\n{results['sample_dir']}: {results['num_examples']} examples, {k} sample(s) per example")
    if "whn" in results:
        whn = results["whn"]
        columns = [s for s in SCENARIOS if s in whn] + ["overall"]
        table = [["one sample"] + [whn[c]["frames_0_24"]["mse"] for c in columns],
                 [f"mean of {k} samples"] + [whn[c]["frames_0_24"]["mse_mean"] for c in columns]]
        table += [[f"best of {j}"] + [whn[c]["frames_0_24"]["best_of_k"][j] for c in columns]
                  for j in sample_counts(k) if j > 1]
        print("\nMSE (px^2), frames 0-24")
        print(tabulate.tabulate(table, headers=[""] + columns, floatfmt=".2f"))
    if "kubric" in results:
        kub = results["kubric"]
        table = [[g, v["num_examples"], v.get("sample_0"), v.get("mean"), v.get("std")] for g, v in kub["fvmd"].items()]
        print("\nFVMD (each sample index against the observed futures)")
        print(tabulate.tabulate(table, floatfmt=".1f", headers=["examples of", "n", "sample 0", "mean over samples", "std"]))
        if kub["lrtl"]:
            table = [[g, v["num_examples"], v["num_instances"], v["lrtl"]["mean"], v["lrtl_ground_truth"]]
                     for g, v in kub["lrtl"].items()]
            print("\nLRTL on rigid objects (mean over samples)")
            print(tabulate.tabulate(table, floatfmt=".3f", headers=["rigid examples of", "n", "objects", "LRTL", "(CoTracker3)"]))
    if results.get("additional_metrics", {}).get("rigid_fit"):
        table = [[g, v["num_examples"], v["num_instances"], v["rigid_fit"]["mean"], v["rigid_fit_ground_truth"],
                  v.get("num_instances_moving"), v.get("object_motion_moving", {}).get("mean"),
                  v.get("object_motion_moving_ground_truth")] for g, v in results["additional_metrics"]["rigid_fit"].items()]
        print("\n3D rigid fit of the rigid objects (mean over samples)")
        print(tabulate.tabulate(table, floatfmt=".3f", headers=[
            "rigid examples of", "n", "objects", "rigid fit px", "(CoTracker3)", "moving objects", "motion px/frame",
            "(CoTracker3)"]))


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def evaluate(sample_dir, data_root, groups=GROUPS, workers=16, output=None):
    rows = read_manifest(data_root)
    if len(rows) != NUM_EXAMPLES:
        raise RuntimeError(f"{data_root}: {len(rows)} examples, expected {NUM_EXAMPLES}")
    predictions = Predictions(sample_dir, [r["name"] for r in rows])
    missing = [r["name"] for r in rows if r["name"] not in predictions]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(rows)} examples have no prediction in {sample_dir} "
                                f"(e.g. {', '.join(missing[:3])})")
    init = (str(data_root), str(sample_dir), tuple(groups), [r["name"] for r in rows])
    labels = point_instances(rows)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=init) as pool:
        tasks = [(row, labels[row["name"]]) for row in rows]
        results = list(tqdm(pool.map(evaluate_example, tasks, chunksize=4), total=len(rows), desc="examples"))
    counts = {r["num_samples"] for r in results}
    if len(counts) != 1:
        raise ValueError(f"examples have different numbers of samples: {sorted(counts)}")

    report = dict(sample_dir=str(sample_dir), data_root=str(data_root), num_examples=len(results),
                  num_samples=counts.pop())
    if "whn" in groups:
        report["whn"] = aggregate_whn(results)
    with threadpool_limits(limits=workers):
        if "kubric" in groups:
            report["kubric"] = aggregate_kubric(results)
    if "additional_metrics" in groups:
        report["additional_metrics"] = aggregate_additional_metrics(results)
    report["settings"] = dict(lrtl_margin=LRTL_MARGIN, lrtl_min_points=LRTL_MIN_POINTS, lrtl_moving=LRTL_MOVING,
                              object_classes=list(OBJECT_CLASSES), non_rigid=list(OBJECT_CLASSES[1:]))
    report["excluded"] = count_excluded(results)
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump(to_jsonable(report), f, indent=2)
    print_report(report)
    if output is not None:
        print(f"\nsaved {output}")
    return report


def main():
    parser = argparse.ArgumentParser(prog="python -m trackbench.physics101",
                                     description="Evaluate generated point trajectories on Physics 101 (validation).")
    parser.add_argument("sample_dir", type=Path, help="forecasts: <name>.npy, <name>.npz (key `tracks`) or .npz archives")
    parser.add_argument("--data_root", type=Path, required=True,
                        help="extracted dataset with validation/manifest.jsonl (scripts/download_physics101.py)")
    parser.add_argument("--metrics", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--output", type=Path, default=None,
                        help="results JSON (default: <sample_dir>/metrics_physics101.json)")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = parser.parse_args()
    evaluate(args.sample_dir, args.data_root, groups=args.metrics, workers=args.workers,
             output=args.output or args.sample_dir / "metrics_physics101.json")


if __name__ == "__main__":
    main()
