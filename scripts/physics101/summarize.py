import argparse
import glob
import json
from pathlib import Path

import numpy as np

SCENARIOS = ("fall", "liquid", "multi", "ramp", "spring")
FIT = "additional_metrics/rigid_fit/all"


def get(result, path):
    for key in path.split("/"):
        if result is None or key not in result:
            return None
        result = result[key]
    return result


def cell(label, header, values, fmt, best):
    missing = [i for i, v in enumerate(values) if v is None]
    if len(missing) == len(values):
        return "-"
    if missing:
        raise SystemExit(f"{label}: no value of {header} in result file(s) {missing}")
    if len(values) == 1:
        return fmt.format(values[0])
    return fmt.format(float(np.mean(values))) + (f" ({fmt.format(min(values))})" if best else "")


def tables(k):
    mse = [(s.capitalize(), f"whn/{s}/frames_0_24/mse", "{:.2f}", True) for s in SCENARIOS]
    mse += [("Mean", "whn/overall/frames_0_24/mse", "{:.2f}", True),
            (f"Best-of-{k}", f"whn/overall/frames_0_24/best_of_k/{k}", "{:.2f}", True)]
    extended = [("FVMD", "kubric/fvmd/all/mean", "{:,.0f}", True),
                ("LRTL", "kubric/lrtl/all/lrtl/mean", "{:.2f}", True),
                ("3D rigid fit (px)", f"{FIT}/rigid_fit/mean", "{:.2f}", True),
                ("Object motion, moving objects (px / frame)", f"{FIT}/object_motion_moving/mean", "{:.2f}", False)]
    reference = [None, "kubric/lrtl/all/lrtl_ground_truth", f"{FIT}/rigid_fit_ground_truth",
                 f"{FIT}/object_motion_moving_ground_truth"]
    return [("MSE (px^2), frames 0-24, one sample; Mean: unweighted mean of the scenarios", mse, None),
            ("FVMD, LRTL, 3D rigid fit and object motion, mean over samples", extended, reference)]


def main():
    parser = argparse.ArgumentParser(description="Average (Best) over result files of trackbench.physics101.")
    parser.add_argument("--row", action="append", required=True, metavar="LABEL=GLOB",
                        help="a line of every table: its label and its result file(s)")
    parser.add_argument("--out", help="also write the tables here")
    args = parser.parse_args()

    rows = []
    for spec in args.row:
        label, pattern = spec.split("=", 1)
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"--row {spec!r}: no file matches {pattern}")
        rows.append((label, [json.load(open(p)) for p in paths]))
    k = max(r["num_samples"] for _, results in rows for r in results)
    out = []
    for title, columns, reference in tables(k):
        out += [f"## {title}", "", "| method | " + " | ".join(c[0] for c in columns) + " |",
                "|---|" + "---|" * len(columns)]
        if reference is not None:
            observed = rows[0][1][0]
            out.append("| CoTracker3 tracks | " + " | ".join(
                "-" if path is None or get(observed, path) is None else c[2].format(get(observed, path))
                for path, c in zip(reference, columns)) + " |")
        for label, results in rows:
            out.append(f"| {label} | " + " | ".join(
                cell(label, header, [get(r, path) for r in results], fmt, best) for header, path, fmt, best in columns) + " |")
        out.append("")
    text = "\n".join(out)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
