# Near-field source localization with a hybrid MVDR receiver

How many transmitters can a receiver locate from just 16 snapshots? This PyTorch project uses a reconfigurable intelligent surface (RIS) to vary the measurements across snapshots. A neural network estimates the spatial covariance, and a minimum variance distortionless response (MVDR) scan finds the directions and ranges of the sources. The receiver can run without knowing the source count.

This is my earlier work on covariance estimation and beamforming. My later [RSSE paper](https://arxiv.org/abs/2612.36076) studies pilot collisions with a different receiver. The code here implements the MVDR approach.

## Try it on a CPU

Run these commands from the repository root. The examples were tested with Python 3.12 and PyTorch 2.6 on Linux. Neither example requires a checkpoint or a GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ris_pytorch_pipeline.regression_tests mvdr_lowrank \
  --device cpu --n 3 --grid_phi 61 --grid_theta 31
```

The training code computes the MVDR spectrum from low-rank factors. This check compares it with an explicit matrix inverse on the same random covariances. Each trial requires a spectrum correlation of at least 0.995 and a peak within one grid cell. A successful run prints

```text
✅ mvdr_lowrank_equivalence_test passed (n_trials=3, min_corr=0.995)
```

This checks the numerical agreement of two implementations. Measuring localization accuracy requires a trained receiver and labeled scenes.

## Generate a small dataset

This example creates 16 synthetic scenes in a separate directory. Choose a fresh output directory to keep existing data intact.

```bash
python -m ris_pytorch_pipeline.ris_pipeline pregen-split \
  --n-train 8 --n-val 4 --n-test 4 --shard 4 --seed 42 --out_dir example_data
python - <<'PY'
import numpy as np

with np.load("example_data/train/shard_000.npz") as data:
    for key in ("y", "H", "codes", "R_samp"):
        print(key, data[key].shape)
PY
```

Expect two training shards, one validation shard and one test shard. Each contains four scenes. The last axis stores real and imaginary parts.

| Key | Shape in this example | Contents |
| --- | --- | --- |
| `y` | (4, 16, 16, 2) | Received samples by snapshot and base-station antenna |
| `H` | (4, 16, 16, 2) | Channel features for the network |
| `codes` | (4, 16, 144, 2) | RIS phase codes by snapshot and surface element |
| `R_samp` | (4, 144, 144, 2) | Sample covariance in the RIS element domain |

## How the receiver works

1. **Estimate the covariance.** The [network](ris_pytorch_pipeline/model.py) predicts low-rank factors for angle and range. The [inference code](ris_pytorch_pipeline/infer.py) constructs a covariance matrix and can blend it with the sample covariance.
2. **Scan direction and range.** The [MVDR implementation](ris_pytorch_pipeline/music_gpu.py) evaluates near-field steering vectors at several ranges. It keeps the strongest response at each azimuth and elevation.
3. **Locate the sources.** Peaks in the spectrum determine the detections. An optional learned refiner can adjust the spectrum. If the refiner is missing or fails its checks, the default receiver falls back to the MVDR peaks.

For inference, call `hybrid_estimate_final(model, sample)` with a trained model and one scene. Supply `y`, `H` and `codes` without the batch dimension. Complex arrays are also accepted under `y_cplx`, `H_cplx` and `codes_cplx`. The function returns three lists in matching order, with azimuth and elevation in radians and range in meters.

## Running larger experiments

[System defaults](ris_pytorch_pipeline/configs.py) use 16 base-station antennas, a 12 × 12 RIS and 16 snapshots. The simulated region spans ±60° in azimuth, ±30° in elevation and 0.5–10 m in range. The raw MVDR scan uses 361 azimuth samples and 181 elevation samples. The CPU check above uses a smaller grid for speed.

The [experiment CLI](ris_pytorch_pipeline/ris_pipeline.py) separates data generation, hyperparameter search, backbone training, optional refiner training and evaluation. Inspect the arguments before starting a full run. The default split contains 208,000 scenes, and training with `--use_shards` reads from `data_shards_M64_L16` by default.

```bash
python -m ris_pytorch_pipeline.ris_pipeline pregen-split --help
python -m ris_pytorch_pipeline.ris_pipeline hpo --help
python -m ris_pytorch_pipeline.ris_pipeline train --help
python -m ris_pytorch_pipeline.ris_pipeline train-refiner --help
python -m ris_pytorch_pipeline.ris_pipeline suite --help
```

Pass a trained backbone via `--backbone_ckpt` when training the refiner. For a short evaluation after training, use `suite --limit 1` to limit each sweep. The separate `bench` command accepts `--tag` for naming its output CSV.
