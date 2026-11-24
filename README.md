# grain-dynamics-sim

Simulation of a ball rolling down an inclined, rough (sandpaper) surface, and comparison of the
simulated trajectories with tracked experiments. The Python package is `rough_slope_sim`.

You choose one of two workflows:

| | Workflow | Command | Input |
|---|---|---|---|
| **A** | Comparison with experiment | `compare` | trajectory `.txt` files (+ optional alignment screenshots) |
| **B** | Simulation only | `simulate` | command-line flags (defaults in `config.py`) |

Both workflows run the **same** physics, analysis and plotting code. Only the way the settings
are obtained differs.

---

## 1. Installation (uv)

```bash
uv sync                  # installs the project and its dependencies (editable)
uv sync --extra align    # additionally installs OpenCV, needed only for the `align` command
```

Everything is then run through uv:

```bash
uv run rough-slope --help
```

`uv run python -m rough_slope_sim --help` does the same thing.

A CUDA-capable GPU is used automatically for terrain generation and the ensemble simulation if
PyTorch can see one. Otherwise everything runs on the CPU (the ensemble is then parallelised
over processes). Use `--no-gpu` to force the CPU.

---

## 2. Project layout

```
grain-dynamics-sim/
├── pyproject.toml
├── src/rough_slope_sim/
│   ├── config.py       # all dataclasses; RunConfig holds every user-facing default
│   ├── cli.py          # command line: compare | simulate | align
│   ├── workflow.py     # run_simulation (B), run_comparison / run_comparison_batch (A)
│   ├── experiment.py   # file-name parsing, trajectory loading, alignment.txt reader
│   ├── alignment.py    # alignment check on screenshots (needs OpenCV)
│   ├── terrain.py      # terrain generation (heightmap, gradients), Nanovea grit data
│   ├── simulation.py   # ball physics: single ball (CPU) and vectorised ensemble (GPU)
│   ├── analysis.py     # slices, variance, diffusion, distribution metrics
│   └── plotting.py     # all figures
├── scripts/            # one-off exploration scripts (not part of the A/B workflow)
└── output/             # default output directory
```

---

## 3. Workflow A: compare with experiment

```bash
uv run rough-slope compare --exp-root ../grain-dynamics-analysis/processing_results
```

For every experiment found under `--exp-root` it:

1. reads the settings from the **file name** (grits, angle, ball size, see section 5),
2. loads the trajectories from the `.txt` file and aligns them (downslope = +X, release at X = 0.1 cm),
3. takes the release range in Y from the tracked starting points,
4. generates the terrain and simulates an ensemble of `max(n_tracks, n_balls)` balls,
5. computes diffusion coefficients, per-slice distribution metrics and all plots,
6. writes everything to `output/<experiment name>/` and a summary to `output/batch_summary_metrics.csv`.

Useful options:

```bash
# only some experiments (substring match on the file/folder name)
uv run rough-slope compare --only iso_240 clockwise

# use CPU, 300 balls, custom output directory
uv run rough-slope compare --no-gpu --n-balls 300 --out-dir output/run2

# centre the release range on the alignment result instead of the tracked starts
uv run rough-slope compare --start-y-source alignment
```

### How experiments are found

* **New style:** every file matching the pattern in section 5 is one experiment.
* **Old style (fallback):** a folder containing `.txt` files but no new-style file is one
  experiment. Its grits are read from the folder name (`80/180P_mid`, `80/180P_tilted2`, `120P`, ...).
  Old-style names contain no angle or ball size, so `--slope-angle` and the default ball are used.

---

## 4. Workflow B: simulation only

```bash
uv run rough-slope simulate --grit-left 80 --grit-right 180 --start-y 11.5 --y-spread 2
```

Every flag is optional. Missing flags use the defaults in `RunConfig` (`src/rough_slope_sim/config.py`).
Results go to `output/simulation/`.

```bash
# single-grit surface, 30 degrees, 200 balls
uv run rough-slope simulate --grit-left 120 --grit-right 120 --slope-angle 30 --n-balls 200
```

Surface convention: the **left** grit covers Y < width/2 (11.5 cm), the **right** grit covers the
other half. If both grits are equal the surface is treated as single-grit.

---

## 5. Experiment file names

Trajectory files are expected to be named

```
<mat>_<sandpaper>_ang<angle>_grain<size>_<additional>_<YYYY-MM-DD_HH-MM-SS>_trajectories.txt
```

| field | meaning | examples |
|---|---|---|
| `mat` | `com` (composite) or `iso` (isotropic) | `com`, `iso` |
| `sandpaper` | grit on the left and right half; a missing second number means the whole board has the first grit | `400-80`, `400--`, `1000` |
| `ang<angle>` | incline angle in degrees (sets the slope and the projected length) | `ang30` |
| `grain<size>` | ball size; `25` is read as a 2.5 mm diameter (radius 0.125 cm) | `grain25` |
| `additional` | free text, only stored in the summary; may be empty | `clockwise`, `height-difference` |

Examples that are parsed:

```
com_400-80_ang30_grain25___2026-11-10_11-41-55_trajectories.txt           -> 400 | 80, dual
com_400--_ang30_grain25_clockwise_2026-11-10_10-51-24_trajectories.txt    -> 400 everywhere
iso_1000_ang30_grain25_height-difference_2026-11-10_12-04-20_trajectories.txt
iso_240_ang30_grain25__2026-11-10_13-53-48_trajectories.txt
```

Parsing is done in `experiment.py` (`parse_experiment_name`). Change it there if your naming changes.

### Trajectory file contents

Whitespace-, comma- or semicolon-separated table with a header containing the columns
`ball_id` (or `particle` / `track_id`), `frame`, `x`, `y` (or `pos_x` / `pos_y`). Units are guessed
from the magnitude of the coordinates (pixels, mm or cm). This is a heuristic, see `_guess_scale`
in `experiment.py`.

---

## 6. Alignment check (optional)

Detects the surface seam and the white entrainer in the screenshots (`.jpg`) and measures their
offset.

```bash
uv sync --extra align
uv run rough-slope align --root ../grain-dynamics-analysis/processing_results
```

For every folder it writes next to `--root` (in `annotated_alignment_results/<folder>/`):

* `annotated_<image>.png`: overlay with frame centre, seam and entrainer,
* `alignment.txt`: mean values over all images in that folder, including `mean_start_y_cm`
  (the entrainer centre across the board width).

`compare` reads this file automatically and prints the value next to the tracked mean start Y.
By default it does **not** change the simulation. With `--start-y-source alignment` the release
range is re-centred on `mean_start_y_cm` (its width stays that of the tracked starts).
The directory is `annotated_alignment_results` next to `--exp-root`, or set `--alignment-dir`.

---

## 7. Settings reference

All defaults live in `RunConfig` (`config.py`).

| flag | default | used in | meaning |
|---|---|---|---|
| `--slope-angle` | 30 | A, B | incline in degrees (A: only if the name has no `angNN`) |
| `--ramp-length` | 29 | A, B | physical ramp length in cm; projected length is `ramp_length * cos(angle)` |
| `--ball-radius` | 0.125 | A, B | ball radius in cm (A: overrides `grainNN`) |
| `--n-balls` | 150 | A, B | ensemble size (A: at least the number of tracks) |
| `--sampling` | `hybrid` | A, B | release-Y sampling: `hybrid` = 50 % uniform + 50 % truncated Gaussian; `jitter` = original `EnsembleConfig` sampling |
| `--seed` | 42 | A, B | random seed (sampling and terrain) |
| `--fps` | 60 | A, B | experimental frame rate, used for the diffusion fit |
| `--t-min`, `--t-max` | 0.05, 0.70 | A, B | time window (s) of the diffusion fit |
| `--x-slices` | 5 15 25 | A, B | three downslope positions (cm) for the cross-section plots |
| `--out-dir` | `output` | A, B | output directory |
| `--no-gpu` | off | A, B | force CPU |
| `--grit-left`, `--grit-right` | 80, 180 | B | grit of the left / right half |
| `--start-x` | 0.1 | B | release X in cm |
| `--start-y` | 11.5 | B | centre of the release range in Y |
| `--y-spread` | 2.0 | B | release range is `start-y ± y-spread` |
| `--only` | all | A | only experiments whose name contains one of these strings |
| `--exp-root` | `../grain-dynamics-analysis/processing_results` | A | where the experiments are |
| `--alignment-dir` | sibling `annotated_alignment_results` | A | where `alignment.txt` files are |
| `--start-y-source` | `trajectories` | A | `trajectories` or `alignment` |

Constraints: give **exactly three** `--x-slices` (the plot has three panels) and keep them smaller
than the projected ramp length (about 25.1 cm at 30 degrees).

Physics constants (time step, total time, gravity, friction) are in `PhysicsConfig`; ball mass and
radius in `BallConfig`. Change them in `config.py`.

---

## 8. Output files

Per experiment (`output/<name>/`) or `output/simulation/`:

| file | content |
|---|---|
| `trajectories_comparison.png` | trajectories on the full 23 × 29 cm plane + three cross-section histograms (experiment vs. simulation) |
| `terrain_3d.png` | terrain surface with normals |
| `trajectories_3d.png` | simulated trajectories over the terrain |
| `ball_surface_closeup.png` | true-scale ball on the grains |
| `variance_over_time.png` | Var(Y) on the diffusion-fit time grid |
| `variance_full_time.png` | Var(Y) over the whole simulated time |
| `distribution_x<X>.png` | Y distribution at each slice, experiment vs. simulation (A only) |
| `metrics.csv` | diffusion coefficients and per-slice metrics (Wasserstein, KS, variance ratio) |

Mode A additionally writes `output/batch_summary_metrics.csv` with one row per experiment.

Diffusion values: `D_y` in cm²/s (Var(Y) against time) and `D_s` in cm²/cm (Var(Y) against
downslope position).

---

## 9. Using the code from Python

Same functionality without the command line:

```python
from rough_slope_sim import RunConfig, run_simulation, run_comparison_batch

# B) simulation only
cfg = RunConfig(grit_left=80, grit_right=180, slope_angle=30, n_balls=200)
run_simulation(cfg)

# A) comparison with experiments
run_comparison_batch(
    "../grain-dynamics-analysis/processing_results",
    RunConfig(out_dir="output/run1"),
    only=["iso_240"],
)
```

Lower-level building blocks:

```python
from rough_slope_sim import RunConfig, Trajectory, trajectories_at_x_slice
from rough_slope_sim.workflow import build_terrain, run_ensemble
from rough_slope_sim.analysis import calculate_diffusion_coefficients

cfg = RunConfig()
terrain = build_terrain(cfg)
y_min, y_max = cfg.y_range
trajs = run_ensemble(cfg, terrain, y_min, y_max, n_balls=100)   # list[Trajectory]

y_at_15 = trajectories_at_x_slice(trajs, 15.0)                  # lateral positions at X = 15 cm
diff = calculate_diffusion_coefficients(trajs, fps=60, t_min=0.05, t_max=0.70)
print(diff["D_y"], diff["D_s"])
```

---

## 10. Known limitations

* `calculate_diffusion_coefficients` is a reconstruction of the original function (Var(Y) fitted
  against time and against mean X). Verify it against your original before using the numbers.
* On the GPU path a ball's trajectory is not cut when it leaves the ramp, unlike on the CPU path.
* Unit detection of the experimental files is a magnitude heuristic.
* The interface between the two grits is always at `width / 2`; `interface_y` only affects plots.
* `plot_calibrated_sandpaper_panel` still expects an older `NANOVEA_DATA` layout and does not
  currently work.
* The close-up plot is rendered at a fixed position (X = 10 cm).