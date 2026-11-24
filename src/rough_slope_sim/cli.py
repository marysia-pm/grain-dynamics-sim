<<<<<<< HEAD
=======
"""Command-line interface for generating and exporting rough slope terrains."""
>>>>>>> 6401a45db9dff95dc7be36989b056b9321a235d0

"""Command line entry point.
 
  python -m rough_slope_sim compare  --exp-root ../grain-dynamics-analysis/processing_results
  python -m rough_slope_sim simulate --grit-left 80 --grit-right 180 --start-y 11.5
  python -m rough_slope_sim align    --root ../grain-dynamics-analysis/processing_results
 
Every flag is optional; defaults live in `RunConfig` (config.py).
"""
 
from __future__ import annotations
 
import argparse
import dataclasses
from pathlib import Path
<<<<<<< HEAD
 
from .config import RunConfig
 
 
def _add_common(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("run settings (defaults: see RunConfig)")
    g.add_argument("--slope-angle", type=float, help="incline angle in degrees (compare: used only if the name has no angNN)")
    g.add_argument("--ball-radius", type=float, help="ball radius in cm (compare: overrides grainNN from the name)")
    g.add_argument("--ramp-length", type=float, help="physical ramp length (cm)")
    g.add_argument("--n-balls", type=int, help="ensemble size (compare: at least the number of tracks)")
    g.add_argument("--sampling", choices=["hybrid", "jitter"], help="release-Y sampling")
    g.add_argument("--seed", type=int)
    g.add_argument("--fps", type=float, help="experimental frame rate")
    g.add_argument("--t-min", type=float, help="diffusion fit window start (s)")
    g.add_argument("--t-max", type=float, help="diffusion fit window end (s)")
    g.add_argument("--x-slices", type=float, nargs="+", help="downslope slice positions (cm)")
    g.add_argument("--out-dir", type=Path, help="output directory")
    g.add_argument("--no-gpu", dest="use_gpu", action="store_const", const=False, help="force CPU")
 
 
def _cfg(args: argparse.Namespace) -> RunConfig:
    names = {f.name for f in dataclasses.fields(RunConfig)}
    return RunConfig(**{k: v for k, v in vars(args).items() if k in names and v is not None})
 
 
def main() -> None:
    parser = argparse.ArgumentParser(prog="rough_slope_sim", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
 
    a = sub.add_parser("compare", help="A) compare simulation with experiments")
    a.add_argument("--exp-root", type=Path, default=Path("../grain-dynamics-analysis/processing_results"),
                   help="directory with one subfolder per experiment")
    a.add_argument("--only", nargs="+", help="only experiments whose file/folder name contains one of these strings")
    a.add_argument("--alignment-dir", type=Path, help="where alignment.txt files live (default: sibling 'annotated_alignment_results')")
    a.add_argument("--start-y-source", choices=["trajectories", "alignment"], default="trajectories",
                   help="centre the release-Y range on the tracked starts (default) or on the alignment result")
    _add_common(a)
 
    b = sub.add_parser("simulate", help="B) simulation only")
    b.add_argument("--grit-left", type=float)
    b.add_argument("--grit-right", type=float)
    b.add_argument("--start-x", type=float)
    b.add_argument("--start-y", type=float, help="centre of release range (cm)")
    b.add_argument("--y-spread", type=float, help="release range is start-y +/- y-spread")
    _add_common(b)
 
    c = sub.add_parser("align", help="run the alignment check on screenshots")
    c.add_argument("--root", type=Path, default=Path("../grain-dynamics-analysis/processing_results"))
 
    args = parser.parse_args()
 
    if args.mode == "compare":
        from .workflow import run_comparison_batch
        run_comparison_batch(args.exp_root, _cfg(args), args.alignment_dir, args.start_y_source, args.only)
    elif args.mode == "simulate":
        from .workflow import run_simulation
        run_simulation(_cfg(args))
    else:
        from .alignment import process_dataset_directory  # needs opencv
        process_dataset_directory(args.root)
 
 
=======
import sys
import numpy as np

# Ensure root package import directory ('src') is in sys.path
package_root = Path(__file__).resolve().parents[1]
if str(package_root) not in sys.path:
    sys.path.insert(0, str(package_root))

from rough_slope_sim.plotting import (
    plot_ball_surface_closeup,
    plot_calibrated_sandpaper_panel,
    plot_terrain_3d,
)
from rough_slope_sim.terrain import (
    Terrain,
    generate_calibrated_sandpaper,
    generate_galton_board,
)


def save_all_terrain_plots(terrain: Terrain, output_dir: Path, surface_type: str) -> None:
    """Generates and exports all available surface visualization plots to the output directory."""
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 3D Surface with Normal Vectors
    try:
        fig_3d = plot_terrain_3d(terrain)
        path_3d = output_dir / "terrain_3d_normals.png"
        fig_3d.savefig(path_3d, dpi=300, bbox_inches="tight")
        plt.close(fig_3d)
        print(f"Saved plot image to '{path_3d}'")
    except Exception as err:
        print(f"Could not generate 3D terrain plot: {err}")

    # 2. Contact Close-up Map
    try:
        center_x = (terrain.x_bounds[0] + terrain.x_bounds[1]) / 2.0
        center_y = (terrain.y_bounds[0] + terrain.y_bounds[1]) / 2.0
        fig_closeup = plot_ball_surface_closeup(
            terrain=terrain,
            ball_radius=0.125,
            ball_x=center_x,
            ball_y=center_y,
        )
        path_closeup = output_dir / "ball_surface_closeup.png"
        fig_closeup.savefig(path_closeup, dpi=300, bbox_inches="tight")
        plt.close(fig_closeup)
        print(f"Saved plot image to '{path_closeup}'")
    except Exception as err:
        print(f"Could not generate ball close-up plot: {err}")

    # 3. Calibrated Sandpaper Multi-panel Comparison (Sandpaper surfaces only)
    if surface_type == "sandpaper":
        try:
            fig_panel = plot_calibrated_sandpaper_panel()
            path_panel = output_dir / "sandpaper_benchmark_panel.png"
            fig_panel.savefig(path_panel, dpi=300, bbox_inches="tight")
            plt.close(fig_panel)
            print(f"Saved plot image to '{path_panel}'")
        except Exception as err:
            print(f"Could not generate sandpaper panel plot: {err}")

    plt.close("all")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rough Slope Simulation - Terrain Generation CLI")

    # Surface options
    parser.add_argument("--surface", type=str, choices=["sandpaper", "galton"], default="sandpaper")
    parser.add_argument("--ramp-length", type=float, default=29.0)
    parser.add_argument("--length-y", type=float, default=23.0)
    parser.add_argument("--slope-angle", type=float, default=30.0)
    parser.add_argument("--resolution", type=int, default=2500, help="Grid points per axis (both X and Y)")
    parser.add_argument(
        "--resolution-x", type=int, default=None, help="Grid points along X; overrides --resolution for X"
    )
    parser.add_argument(
        "--resolution-y", type=int, default=None, help="Grid points along Y; overrides --resolution for Y"
    )
    parser.add_argument("--seed", type=int, default=42)

    # Sandpaper options
    parser.add_argument("--grit-rough", type=float, default=80.0)
    parser.add_argument("--grit-smooth", type=float, default=None)
    parser.add_argument("--tile-size-cm", type=float, default=0.20)

    # Galton options
    parser.add_argument("--peg-radius", type=float, default=0.30)
    parser.add_argument("--peg-height", type=float, default=0.20)
    parser.add_argument("--peg-dx", type=float, default=2.0)
    parser.add_argument("--peg-dy", type=float, default=1.5)
    parser.add_argument("--peg-staggered", action="store_true", default=True)
    parser.add_argument("--no-peg-staggered", action="store_false", dest="peg_staggered")
    parser.add_argument("--peg-x-start", type=float, default=5.0)
    parser.add_argument("--peg-x-end", type=float, default=None)
    parser.add_argument(
        "--peg-shape", type=str, choices=["paraboloid", "gaussian", "cylinder"], default="cylinder"
    )

    # Output options
    parser.add_argument("-o", "--output", type=str, default=None, help="Save array data (.npz)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory path to save generated terrain plot images (e.g. output/galton)",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.surface == "galton":
        terrain = generate_galton_board(
            ramp_length=args.ramp_length,
            length_y=args.length_y,
            slope_angle=args.slope_angle,
            peg_radius=args.peg_radius,
            peg_height=args.peg_height,
            peg_dx=args.peg_dx,
            peg_dy=args.peg_dy,
            peg_staggered=args.peg_staggered,
            peg_x_start=args.peg_x_start,
            peg_x_end=args.peg_x_end,
            peg_shape=args.peg_shape,
            resolution=args.resolution,
            resolution_x=args.resolution_x,
            resolution_y=args.resolution_y,
        )
    else:
        terrain = generate_calibrated_sandpaper(
            grit_rough=args.grit_rough,
            grit_smooth=args.grit_smooth,
            slope_angle=args.slope_angle,
            ramp_length=args.ramp_length,
            length_y=args.length_y,
            resolution=args.resolution,
            resolution_x=args.resolution_x,
            resolution_y=args.resolution_y,
            tile_size_cm=args.tile_size_cm,
            seed=args.seed,
        )

    print(f"Generated {args.surface} grid: {terrain.height_map.shape}")

    if args.output:
        np.savez_compressed(
            args.output, height_map=terrain.height_map, x_grid=terrain.x_grid, y_grid=terrain.y_grid
        )
        print(f"Saved binary mesh to '{args.output}'")

    if args.output_dir:
        save_all_terrain_plots(terrain, output_dir=args.output_dir, surface_type=args.surface)


>>>>>>> 6401a45db9dff95dc7be36989b056b9321a235d0
if __name__ == "__main__":
    main()
 