# whn-trackbench

Scoring code for generated point trajectories on Kubric-A and Physics 101, following the evaluation of [What Happens
Next?](https://arxiv.org/abs/2509.21592) (WHN). The Python package inside is called `trackbench`.

## Setup

Create the environment, then run all commands below from the root of this repository with the Python of that
environment.

```bash
conda env create -p <folder> -f envs/jtt-score.yml
```

The Kubric-A download script also needs `huggingface_hub`, which is not part of this environment, so run that one
script with any Python that has it.

## Kubric-A

Download the benchmark first. It ends up in `<dir>/256x256/train`.

```bash
python scripts/download_benchmark.py --out <dir>
```

By default, the scripts use the in-distribution split `rval`. For the out-of-distribution split, add `--split rood` to
the download command and to both scoring commands below. Both splits can share the same `<dir>`.

Your predictions (the folder called `<samples>` below) should mirror the layout of the benchmark: one folder per
sequence, named like the sequence folder (for example `movi_a_rval_movi_a_rval_000042-000001`), each holding a file
`gridtracks32x32.pt`. That file is a float tensor of shape `[1, 24, 1024, 2]` saved with `torch.save`. It covers 24
frames at 12 fps, with the query points in frame 0. The 1,024 points are the 32×32 query grid (`x, y ∈ {0.5, 8.5, …,
248.5}`) in row-major order, and each entry is an `(x, y)` pixel position in the 256×256 frame.

Scoring takes two commands per sample set. The first computes FVMD (D), FVMD (S), Best-of-K and LRTL, and the second
the 3D rigid fit, object motion and mode coverage. `summarize.py` then prints, for each metric, the average over the
checkpoints of a model and, in parentheses, the best checkpoint. `--steps 60000 100000` keeps the checkpoints from
step 60,000 to 100,000.

```bash
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 python scripts/kubric/score_parallel.py --data_root <dir>/256x256/train \
    --jobs 16 --threads 2 --whn_time_resampling \
    --output results/kubric/<model>/<step>_whn_metrics.json <samples>
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m trackbench --data_root <dir>/256x256/train \
    --include_gt --additional_metrics_only --workers 16 \
    --output results/kubric/<model>/<step>_additional_metrics.json <samples>
python scripts/kubric/summarize.py --steps 60000 100000 \
    --row "<name>=results/kubric/<model>/*_whn_metrics.json,results/kubric/<model>/*_additional_metrics.json"
```

Please name the result files as shown: `<step>` is the seven-digit training step (for example `0060000`), and in a
`--row` the `whn_metrics` files come before the `additional_metrics` ones. Scoring also leaves a small cache file,
`cache_grid32_reference.pt`, in each sequence folder of the benchmark.

## Physics 101

The benchmark files are extracted from the validation tars of the [Physics 101 release of
WHN](https://huggingface.co/datasets/Gabrijel/what-happens-next-physics-101). If you have already downloaded the
tars, point the script at them with `--tars_dir`; otherwise it downloads them itself, which again needs
`huggingface_hub`.

```bash
python scripts/download_physics101.py --tars_dir <dir with validation/*.tar> --out <bench>
```

Predictions (again `<samples>` below) are one array per example, of shape `(K, 30, 1856, 2)` for K samples (a single
sample may also be `(30, 1856, 2)`). There are 30 frames, with the query points in frame 0. The 1,856 points are the
32×58 query grid (`x ∈ {2.5, 10.5, …, 458.5}`, `y ∈ {2.5, 10.5, …, 250.5}`) in row-major order, and each entry is an
`(x, y)` pixel position. You can store them as `<samples>/<name>.npy`, as `<name>.npz` with the key `tracks`, or as
`.npz` archives whose keys are example names. The names are those of `<bench>/validation/manifest.jsonl`.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m trackbench.physics101 <samples> \
    --data_root <bench> --output results/physics101/<model>/<step>.json --workers 16
python scripts/physics101/summarize.py --row "<name>=results/physics101/<model>/*.json"
```
