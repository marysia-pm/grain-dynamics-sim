<<<<<<< HEAD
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
=======
# rough_slope_sim

Physics simulation of a ball rolling/bouncing down a rough inclined plane, used to
compare against experimental grain-dynamics footage. Two surface types are
supported: calibrated **sandpaper** (procedurally generated grains, calibrated
against real Nanovea profilometry measurements) and a **Galton board** (regular
peg lattice), on either a short benchtop ramp or a long, narrow track.

## How it works

- **Coordinate convention:** X-Y is the horizontal ground plane, Z is vertical
  (up). Gravity always points straight down; the incline itself is entirely
  encoded in the terrain's height field, so the ball only "feels" the slope
  through the local surface gradient/normal.
- **Terrain:** a baseline inclined plane with a procedural micro-roughness
  (grains or pegs) added on top, sampled onto a grid and bilinearly
  interpolated for height/gradient/normal queries.
- **Contact model:** instantaneous collision response with restitution, not a
  penalty spring. When the ball touches the surface, it's snapped onto it
  along the local normal and the normal velocity component is reflected and
  scaled by the ball's `restitution`. Coulomb friction (off by default)
  decelerates the tangential velocity while in contact.
- **Ensembles:** many balls can be simulated in parallel (`ProcessPoolExecutor`)
  with jittered starting positions, then compared statistically (Wasserstein
  distance, KS test, variance/diffusion coefficient) against experimental
  trajectories extracted from tracking data.

## Installation

```bash
pip install numpy scipy matplotlib pandas tqdm opencv-python
```

`torch` is an optional dependency (used only for reproducible seeding of the
worker processes) — the package works fine without it.

Requires Python 3.10+ (uses `X | Y` union type hints throughout).

## Project structure

```
rough_slope_sim/            # the package
├── __init__.py             # public API re-exports
├── config.py                # dataclasses: TerrainConfig, BallConfig, PhysicsConfig, SimConfig, EnsembleConfig
├── terrain.py                # terrain generation, Nanovea grit/Sa calibration, Terrain class
├── simulation.py             # physics integration + parallel ensemble runner
├── analysis.py                # statistical comparison, spatial slicing, diffusion coefficient
├── plotting.py                # all figure-generation routines
└── cli.py                     # `python -m rough_slope_sim.cli` terrain-generation CLI

# top-level scripts (outside the package)
├── create_galton.py           # run a Galton-board ensemble, export 5 standard plots
├── run_comparison.py          # batch-compare experiment vs. simulation across surface folders
├── run_long_sim.py            # large (600x30 cm) dual-grit plane simulation
├── compare_initial_velocity.py# compare zero vs. non-zero impact velocity ensembles
├── run_angle_analysis.py      # measure incline angle from a photo
├── run_alignment_check.py     # detect rig alignment offsets from a photo
└── exploring_surfaces.py      # exploratory grain-rendering script (superseded — see note below)
```

## Quickstart

### CLI: generate and export a terrain

```bash
# Sandpaper, default 1000x1000 grid
python -m rough_slope_sim.cli --surface sandpaper --grit-rough 80 --output-dir output/sandpaper

# Long/narrow domain: independent X/Y resolution
python -m rough_slope_sim.cli --surface sandpaper \
    --ramp-length 600 --length-y 30 \
    --resolution-x 2400 --resolution-y 150 \
    --output-dir output/long_plane

# Galton board
python -m rough_slope_sim.cli --surface galton --peg-shape cone --output-dir output/galton
```

### Python API: run an ensemble

```python
from rough_slope_sim import (
    TerrainConfig, BallConfig, PhysicsConfig, SimConfig, EnsembleConfig,
    generate_terrain, run_ensemble_parallel, trajectories_at_x_slice,
    calculate_diffusion_coefficient,
)

terrain = generate_terrain(TerrainConfig(
    ramp_length=29.0, slope_angle=30.0, length_y=23.0,
    grit_rough=80.0, grit_smooth=120.0, roughness_transition_y=11.5,
))

trajectories = run_ensemble_parallel(
    terrain,
    BallConfig(radius=0.125, restitution=0.8),
    PhysicsConfig(gravity=981.0),
    sim_cfg=SimConfig(dt=5e-4, t_max=2.0),
    ensemble_cfg=EnsembleConfig(k_max=150, start_x=0.1, start_y=11.5),
    show_progress=True,
)

y_at_15cm = trajectories_at_x_slice(trajectories, x_slice=15.0)
print("Lateral diffusion coefficient:", calculate_diffusion_coefficient(y_at_15cm, x_slice=15.0))
```

### Comparing against experimental tracking data

```bash
python run_comparison.py --exp-root ../grain-dynamics-analysis/processing_results --out-dir output
```

Each experiment subfolder is matched to a simulated ensemble; outputs are five
plots per folder (contact close-up, 3D terrain, 3D trajectories, histogram,
trajectory+slices) plus a `batch_summary_metrics.csv` with Wasserstein
distance, KS statistic, and diffusion coefficients for every surface.

## Configuration reference

All simulation parameters live in `config.py` as dataclasses:

| Class | Purpose |
|---|---|
| `TerrainConfig` | geometry (`ramp_length`, `slope_angle`, `length_y`), grid `resolution_x`/`resolution_y`, roughness (`grit_rough`/`grit_smooth` or explicit amplitudes), Galton peg parameters |
| `BallConfig` | starting position/velocity, `radius`, `mass`, `restitution`, `friction_mu` |
| `PhysicsConfig` | `gravity` |
| `SimConfig` | `dt`, `t_max`, `save_interval`, `num_workers` |
| `EnsembleConfig` | ensemble size and jitter for randomized starting positions |

`TerrainConfig.z_offset` (default: auto-scaled to the ramp's own drop height)
controls the baseline height of the plane before roughness is added — you
normally don't need to touch it, but it's there if you do.

## Known limitations / recent fixes

- **Long-ramp terrain used to go flat.** The baseline plane's height offset
  was a fixed constant that only worked by coincidence for ~29 cm ramps; on
  longer ramps (e.g. the 600 cm plane in `run_long_sim.py`) the terrain was
  silently clamped flat for most of its length. `z_offset` now auto-scales
  with ramp length.
- **`TerrainConfig.resolution_x`/`resolution_y` used to be ignored** — the
  terrain always used a hardcoded 1000×1000 grid regardless of what you set.
  This is now fixed; independent X/Y resolution is respected everywhere
  (`TerrainConfig`, the CLI, and the `generate_calibrated_sandpaper`/
  `generate_galton_board` convenience functions).
- **Sandpaper Sa calibration** now uses real measured Nanovea Sa-vs-diameter
  data instead of a flat `0.33 * d50` heuristic. Note the two Nanovea tables
  in the codebase (the 11-grit d50 table and the 5-point Sa reference table)
  don't fully agree with each other for the same nominal grit numbers — worth
  reconciling against the full profilometry sheet if exact absolute values
  matter for your comparison.
- **`exploring_surfaces.py` is superseded.** Its grain-rendering scheme
  (spacing, jitter, aspect ratio, real Sa calibration) has been folded into
  `terrain.py`'s main grain generator. The script still works standalone but
  duplicates a function name (`generate_calibrated_sandpaper`) with a
  different signature than the package version — safe to archive/delete once
  you've confirmed you don't need it as a reference.
- Contact restitution below 5 cm/s of relative normal velocity is treated as
  fully inelastic (anti-jitter smoothing) regardless of the configured
  `restitution` — worth knowing if you're tuning bounce behavior for
  slow-rolling contacts.
>>>>>>> 6401a45db9dff95dc7be36989b056b9321a235d0
