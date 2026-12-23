import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

PROTOCOL = [
    ("FVMD (D)", "FVMD_original_dataset", "{:,.0f}", True, "FVMD_original_dataset_check"),
    ("FVMD (S)", "FVMD_original_scene", "{:,.0f}", True, "FVMD_original_scene_check"),
    ("Best-of-K", "best_of_k", "{:.2f}", True, "best_of_k_check"),
    ("LRTL (ALL)", "low_rankness", "{:.2f}", True, "gt_low_rankness"),
    ("LRTL (FG)", "low_rankness_nonbg", "{:.2f}", True, "gt_low_rankness_nonbg"),
    ("3D rigid fit (px)", "rigid_fit_nonbg", "{:.2f}", True, "gt_rigid_fit_nonbg"),
    ("3D rigid fit, with background (px)", "rigid_fit", "{:.2f}", True, "gt_rigid_fit"),
    ("Object motion (px)", "object_motion", "{:.2f}", None, "gt_object_motion"),
]
COVERAGE = [
    ("Diversity (%)", lambda r: 100 * r["diversity_cross_check"] / r["diversity_reference_cross_check"], "{:.1f}", False,
     lambda r: 100 * r["diversity_check"] / r["diversity_reference_check"]),
    ("Recall (%)", lambda r: 100 * r["recall_cross_check"], "{:.1f}", False, lambda r: 100 * r["recall_check"]),
    ("Precision (%)", lambda r: 100 * r["precision_cross_check"], "{:.1f}", False, lambda r: 100 * r["precision_check"]),
]
TABLES = [
    ("Kubric-A", PROTOCOL, "Simulated"),
    ("Mode coverage", COVERAGE, "Simulated"),
]


def load(row):
    label, patterns = row.split("=", 1)
    steps = {}
    for pattern in patterns.split(","):
        for path in sorted(glob.glob(pattern)):
            step = re.search(r"(?<!\d)\d{7}(?!\d)", Path(path).name)
            if step is None:
                raise SystemExit(f"{path}: no seven-digit training step in the file name")
            merged = steps.setdefault(int(step.group()), {})
            merged.update({k: v for k, v in json.loads(Path(path).read_text())["results"].items() if k not in merged})
    return label, dict(sorted(steps.items()))


def value(results, key):
    try:
        v = None if key is None else key(results) if callable(key) else results[key]
    except KeyError:
        return None
    return None if v is None or not np.isfinite(v) else v


def cell(label, header, values, fmt, lower):
    missing = [step for step, v in values.items() if v is None]
    if len(missing) == len(values):
        return "–"
    if missing:
        raise SystemExit(f"{label}: no value of {header} at step(s) {missing}")
    values = list(values.values())
    if len(values) < 2:
        return fmt.format(values[0])
    best = "" if lower is None else f" ({fmt.format(min(values) if lower else max(values))})"
    return fmt.format(float(np.mean(values))) + best


def main():
    parser = argparse.ArgumentParser(description="Average (Best) over the checkpoints of a model, from trackbench results.")
    parser.add_argument("--row", action="append", required=True, metavar="LABEL=GLOB[,GLOB]",
                        help="one line of every table (repeat): a label and the result files of one model")
    parser.add_argument("--steps", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="keep the checkpoints of this range of training steps")
    parser.add_argument("--per_step", action="store_true", help="one line per checkpoint instead of Average (Best)")
    parser.add_argument("--reference", nargs="*", default=[],
                        help="result files of --include_gt with the values of the simulated futures")
    args = parser.parse_args()
    first, last = args.steps or (0, float("inf"))
    rows = []
    for label, steps in map(load, args.row):
        steps = {s: r for s, r in steps.items() if first <= s <= last}
        if args.per_step:
            rows += [(f"{label}, {s // 1000}K", {s: r}) for s, r in steps.items()]
        elif steps:
            rows.append((label + (f", {len(steps)} ckpts" if len(steps) > 1 else ""), steps))
    if not rows:
        raise SystemExit("no result files match")
    simulated = [r for _, steps in rows for r in steps.values()]
    simulated += [json.loads(Path(p).read_text())["results"] for p in args.reference]
    for title, columns, reference_label in TABLES:
        print(f"\n**{title}**\n")
        print("| Model | " + " | ".join(c[0] for c in columns) + " |")
        print("|---|" + "---|" * len(columns))
        reference = [next((v for r in simulated if (v := value(r, c[4])) is not None), None) for c in columns]
        print(f"| {reference_label} | " + " | ".join(c[2].format(v) if v is not None else "–"
                                                     for v, c in zip(reference, columns)) + " |")
        for label, steps in rows:
            print(f"| {label} | " + " | ".join(
                cell(label, c[0], {s: value(r, c[1]) for s, r in steps.items()}, c[2], c[3]) for c in columns) + " |")


if __name__ == "__main__":
    main()
